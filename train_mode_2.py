# train_dqn_multicase.py (with val-profit + TD/HUBER convergence plots)
"""
本训练文件携带TD误差、huber损失、验证集利润的统计
"""
from MapMessage import case_generator, calculate_distances, calculate_times, get_profit
import numpy as np
import joblib
import torch
import torch.optim as optim
from collections import deque
import random
import os
import matplotlib.pyplot as plt

from hh_dqn_utils import (
    initialize_population, safe_zscore, stable_softmax, weighted_sample_without_replacement,
    compute_state_vector, compute_elite_mean, apply_operator,
    QNet, ReplayBuffer, huber_loss
)

# -----------------------------
# 额外：动作采样（带mask）——训练/测试都用同一套
# -----------------------------
def sample_action_from_qnet(qnet, S_t, device, op_mask=None, temperature=1.0, rng=None):
    """
    用 Q 网络输出的 Q 值作为 logits，softmax 后按概率采样动作。
    支持 op_mask（屏蔽某些算子）。
    """
    with torch.no_grad():
        qs = qnet(torch.tensor(S_t, device=device).unsqueeze(0)).squeeze(0)  # [A]
        qs = qs.clone()
        if op_mask is not None and len(op_mask) > 0:
            qs[op_mask] = -1e9

        prob = torch.softmax(qs / max(temperature, 1e-8), dim=0)

        # 数值保护：nan/inf 或 sum 太小 -> 均匀分布（仅对未mask动作）
        if (not torch.isfinite(prob).all()) or float(prob.sum()) <= 1e-12:
            valid = torch.ones_like(prob, dtype=torch.bool)
            if op_mask is not None and len(op_mask) > 0:
                valid[op_mask] = False
            prob = valid.float()
            prob = prob / prob.sum()

        if rng is None:
            action = int(torch.multinomial(prob, 1).item())
        else:
            p = prob.detach().cpu().numpy()
            action = int(rng.choice(np.arange(len(p)), p=p))
        return action, prob.detach().cpu().numpy()


def masked_double_dqn_target(qnet, qtar, s2, gamma, d, op_mask=None):
    """
    Double DQN target，并对 op_mask 动作做屏蔽，避免 target max 选到被禁用动作。
    """
    with torch.no_grad():
        q2_online = qnet(s2)   # [B,A]
        q2_target = qtar(s2)   # [B,A]
        if op_mask is not None and len(op_mask) > 0:
            q2_online = q2_online.clone()
            q2_target = q2_target.clone()
            q2_online[:, op_mask] = -1e9
            q2_target[:, op_mask] = -1e9
        a2 = torch.argmax(q2_online, dim=1, keepdim=True)      # [B,1]
        q_target = q2_target.gather(1, a2)                     # [B,1]
        return q_target


# -----------------------------
# P_bad：SA坏解接受概率
# -----------------------------
def P_bad(t, tmax):
    return 0.20 - 0.19 * (t / max(tmax, 1))


# -----------------------------
# 单个 case 上跑若干步 HH+DQN 训练（核心复用你的原迭代逻辑）
# + 额外：记录 TD_abs_mean / huber_loss
# -----------------------------
def run_one_case_train(
    case_id,
    warehouse_num, scale_people, speed, cost,
    loaded_model, load_scaler,
    pop_size, iters_per_case,
    qnet, qtar, optim_q, replay, device,
    # HH参数
    B, n_elite, Ts, step_cfg, gamma, batch_size, warmup, target_sync, grad_clip,
    improve_hist_len, reward_window_len, mem_window,
    op_mask,
    rng,
    # --- 新增：用于全局记录收敛曲线 ---
    train_metrics,   # dict: {"global_updates":[], "td_abs_mean":[], "huber_loss":[]}
    global_step_base # int: case开始时的全局步数（用于target sync）
):
    # 生成地图case（训练用：不固定seed，让case多样）
    customer_coord, warehouse_coord, distribution_coord = case_generator(scale_people, warehouse_num)
    c2w_dist = calculate_distances(customer_coord, warehouse_coord)
    w2d_dist = calculate_distances(warehouse_coord, distribution_coord)
    c2d_time = calculate_times(speed, c2w_dist, w2d_dist)

    # 初始化种群
    population = initialize_population(pop_size, warehouse_num)
    fitness_values = np.array([
        get_profit(w2d_dist, c2d_time, cost, ind["service"], ind["price"], loaded_model, load_scaler)
        for ind in population
    ], dtype=float)

    action_dim = int(qnet.net[-1].out_features)  # QNet最后一层输出动作数

    # 记忆结构（每个case内部重新初始化更合理）
    op_reward_hist = [deque(maxlen=mem_window) for _ in range(action_dim)]
    op_success_hist = [deque(maxlen=mem_window) for _ in range(action_dim)]
    improve_hist = deque(maxlen=improve_hist_len)
    reward_window = deque(maxlen=reward_window_len)
    reward_window.append(0.0)
    stagnation_len = 0
    last_action = None

    pbest_ind = [{"service": ind["service"].copy(), "price": ind["price"].copy()} for ind in population]
    pbest_fit = fitness_values.copy()
    last_delta = [{"service": np.zeros(warehouse_num), "price": np.zeros(warehouse_num)} for _ in range(pop_size)]

    best_trace = []
    mean_trace = []

    # 统计本case里进行了多少次梯度更新（用于global update计数）
    local_update_count = 0

    for it in range(iters_per_case):
        # 1) 精英
        elite_idx = np.argsort(-fitness_values)[:n_elite]
        elite_mean = compute_elite_mean(population, elite_idx)

        # 2) 状态
        S_t = compute_state_vector(population, fitness_values,
                                   improve_hist, stagnation_len, last_action,
                                   op_reward_hist, op_success_hist, window=5)

        # 3) 抽子群（越差越易抽中）
        zfit, _, _ = safe_zscore(fitness_values)
        score = -zfit
        prob_bad = stable_softmax(score, T=Ts)
        batch_idx = weighted_sample_without_replacement(prob_bad, B)

        # 4) 选算子：完全DQN（rho=0）
        action, _ = sample_action_from_qnet(qnet, S_t, device, op_mask=op_mask, temperature=1.0, rng=rng)

        # 5) 应用算子 + SA接受
        mean_before = float(np.mean(fitness_values))
        best_before = float(np.max(fitness_values))
        gbest_ind = population[int(np.argmax(fitness_values))]

        for idx in batch_idx:
            idx = int(idx)
            parent_fit = float(fitness_values[idx])

            cand, delta = apply_operator(action, idx, population, fitness_values,
                                         gbest_ind, elite_mean, pbest_ind, last_delta,
                                         step_cfg, rng)

            cand_fit = float(get_profit(w2d_dist, c2d_time, cost,
                                        cand["service"], cand["price"],
                                        loaded_model, load_scaler))

            if cand_fit >= parent_fit:
                accept = True
            else:
                accept = (rng.random() < P_bad(it, iters_per_case))

            if accept:
                population[idx] = cand
                fitness_values[idx] = cand_fit
                last_delta[idx] = delta
                if cand_fit > pbest_fit[idx]:
                    pbest_fit[idx] = cand_fit
                    pbest_ind[idx] = {"service": cand["service"].copy(), "price": cand["price"].copy()}
            else:
                last_delta[idx]["service"].fill(0.0)
                last_delta[idx]["price"].fill(0.0)

        # 6) 奖励：R_raw/std_r（你现在版本 clip[-1,1]）
        mean_after = float(np.mean(fitness_values))
        R_raw = (mean_after - mean_before) / (abs(mean_before) + 1e-8)
        reward_window.append(R_raw)
        std_r = float(np.std(reward_window)) + 1e-8
        R_scaled = 1.0 * R_raw / std_r
        R = float(np.clip(R_scaled, -1.0, 1.0))

        improve_hist.append(R_raw)

        best_after = float(np.max(fitness_values))
        stagnation_len = 0 if best_after > best_before else stagnation_len + 1

        success_flag = 1.0 if R_raw > 0 else 0.0
        op_reward_hist[action].append(R)
        op_success_hist[action].append(success_flag)

        # 7) s' + 回放
        last_action = action
        S_t1 = compute_state_vector(population, fitness_values,
                                    improve_hist, stagnation_len, last_action,
                                    op_reward_hist, op_success_hist, window=5)
        done = (it == iters_per_case - 1)
        replay.push(S_t, action, R, S_t1, done)

        # 8) 训练（并记录 TD_abs_mean & HuberLoss）
        if len(replay) >= max(warmup, batch_size):
            s, a, r, s2, d = replay.sample(batch_size=batch_size)

            s = torch.tensor(s, device=device)
            a = torch.tensor(a, device=device, dtype=torch.long).unsqueeze(1)
            r = torch.tensor(r, device=device).unsqueeze(1)
            s2 = torch.tensor(s2, device=device)
            d = torch.tensor(d, device=device).unsqueeze(1)

            q_sa = qnet(s).gather(1, a)
            q_target = masked_double_dqn_target(qnet, qtar, s2, gamma, d, op_mask=op_mask)
            y = r + gamma * (1.0 - d) * q_target

            td = q_sa - y
            loss = huber_loss(td, delta=1.0).mean()

            optim_q.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qnet.parameters(), grad_clip)
            optim_q.step()

            # --- 新增：记录收敛曲线 ---
            td_abs_mean = float(td.detach().abs().mean().item())
            huber = float(loss.detach().item())
            global_update = global_step_base + local_update_count
            train_metrics["global_updates"].append(global_update)
            train_metrics["td_abs_mean"].append(td_abs_mean)
            train_metrics["huber_loss"].append(huber)
            local_update_count += 1

            # 同步 target
            if (global_update % target_sync) == 0:
                qtar.load_state_dict(qnet.state_dict())

        best_trace.append(float(np.max(fitness_values)))
        mean_trace.append(float(np.mean(fitness_values)))

    return {
        "best": float(np.max(fitness_values)),
        "mean": float(np.mean(fitness_values)),
        "best_trace": float(np.max(best_trace)),
        "mean_trace": float(np.max(mean_trace)),
        "updates_in_case": local_update_count
    }


# -----------------------------
# 验证：固定seed生成case，用当前qnet跑HH，但不更新qnet参数
# -----------------------------
def evaluate_one_case_profit(
    seed,
    warehouse_num, scale_people, speed, cost,
    loaded_model, load_scaler,
    pop_size, iters,
    qnet, device,
    B, n_elite, Ts, step_cfg,
    improve_hist_len, mem_window,
    op_mask
):
    # 固定seed，确保case固定
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)

    customer_coord, warehouse_coord, distribution_coord = case_generator(scale_people, warehouse_num)
    c2w_dist = calculate_distances(customer_coord, warehouse_coord)
    w2d_dist = calculate_distances(warehouse_coord, distribution_coord)
    c2d_time = calculate_times(speed, c2w_dist, w2d_dist)

    population = initialize_population(pop_size, warehouse_num)
    fitness_values = np.array([
        get_profit(w2d_dist, c2d_time, cost, ind["service"], ind["price"], loaded_model, load_scaler)
        for ind in population
    ], dtype=float)

    action_dim = int(qnet.net[-1].out_features)

    # 验证阶段也要维持“状态历史”，但不训练
    op_reward_hist = [deque(maxlen=mem_window) for _ in range(action_dim)]
    op_success_hist = [deque(maxlen=mem_window) for _ in range(action_dim)]
    improve_hist = deque(maxlen=improve_hist_len)
    stagnation_len = 0
    last_action = None

    pbest_ind = [{"service": ind["service"].copy(), "price": ind["price"].copy()} for ind in population]
    pbest_fit = fitness_values.copy()
    last_delta = [{"service": np.zeros(warehouse_num), "price": np.zeros(warehouse_num)} for _ in range(pop_size)]

    # 用可复现rng（注意：这里用 numpy default_rng 保持稳定）
    rng = np.random.default_rng(seed)

    qnet.eval()
    for it in range(iters):
        elite_idx = np.argsort(-fitness_values)[:n_elite]
        elite_mean = compute_elite_mean(population, elite_idx)

        S_t = compute_state_vector(population, fitness_values,
                                   improve_hist, stagnation_len, last_action,
                                   op_reward_hist, op_success_hist, window=5)

        # 抽子群
        zfit, _, _ = safe_zscore(fitness_values)
        score = -zfit
        prob_bad = stable_softmax(score, T=Ts)
        batch_idx = weighted_sample_without_replacement(prob_bad, B)

        # DQN选算子（概率采样）
        action, _ = sample_action_from_qnet(qnet, S_t, device, op_mask=op_mask, temperature=1.0, rng=rng)
        last_action = action

        mean_before = float(np.mean(fitness_values))
        best_before = float(np.max(fitness_values))
        gbest_ind = population[int(np.argmax(fitness_values))]

        for idx in batch_idx:
            idx = int(idx)
            parent_fit = float(fitness_values[idx])

            cand, delta = apply_operator(action, idx, population, fitness_values,
                                         gbest_ind, elite_mean, pbest_ind, last_delta,
                                         step_cfg, rng)

            cand_fit = float(get_profit(w2d_dist, c2d_time, cost,
                                        cand["service"], cand["price"],
                                        loaded_model, load_scaler))

            if cand_fit >= parent_fit:
                accept = True
            else:
                accept = (rng.random() < P_bad(it, iters))

            if accept:
                population[idx] = cand
                fitness_values[idx] = cand_fit
                last_delta[idx] = delta
                if cand_fit > pbest_fit[idx]:
                    pbest_fit[idx] = cand_fit
                    pbest_ind[idx] = {"service": cand["service"].copy(), "price": cand["price"].copy()}
            else:
                last_delta[idx]["service"].fill(0.0)
                last_delta[idx]["price"].fill(0.0)

        mean_after = float(np.mean(fitness_values))
        R_raw = (mean_after - mean_before) / (abs(mean_before) + 1e-8)
        improve_hist.append(R_raw)
        best_after = float(np.max(fitness_values))
        stagnation_len = 0 if best_after > best_before else stagnation_len + 1

        success_flag = 1.0 if R_raw > 0 else 0.0
        op_reward_hist[action].append(float(np.clip(R_raw, -1, 1)))
        op_success_hist[action].append(success_flag)

    return float(np.max(fitness_values))


def evaluate_validation_set(
    seeds,
    warehouse_num, scale_people, speed, cost,
    loaded_model, load_scaler,
    pop_size, iters,
    qnet, device,
    B, n_elite, Ts, step_cfg,
    improve_hist_len, mem_window,
    op_mask
):
    vals = []
    for sd in seeds:
        best_profit = evaluate_one_case_profit(
            seed=sd,
            warehouse_num=warehouse_num,
            scale_people=scale_people,
            speed=speed,
            cost=cost,
            loaded_model=loaded_model,
            load_scaler=load_scaler,
            pop_size=pop_size,
            iters=iters,
            qnet=qnet,
            device=device,
            B=B, n_elite=n_elite, Ts=Ts, step_cfg=step_cfg,
            improve_hist_len=improve_hist_len, mem_window=mem_window,
            op_mask=op_mask
        )
        vals.append(best_profit)
    vals = np.array(vals, dtype=float)
    return {
        "vals": vals,
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "min": float(vals.min()),
        "max": float(vals.max()),
    }


def moving_average(x, window=200):
    x = np.asarray(x, dtype=float)
    if len(x) < window:
        return x
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid")


def main():
    # ============ 固定参数 ============
    warehouse_num = 30
    scale_people = 2
    speed = {'veh_speed': 1, 'people_speed': 0.4}
    cost = {'c_fix': 100, 'c_veh': 0.02}

    loaded_model = joblib.load('logit_model.joblib')
    load_scaler = joblib.load('logit_scaler.joblib')

    pop_size = 50

    # ============ 训练设置（按你要求：训练100个case） ============
    num_cases = 200
    iters_per_case = 2000

    # ============ 验证集设置 ============
    validate_every = 10
    val_seeds = [11, 22, 33, 44, 55]      # 5个固定种子（你可以改）
    val_iters = iters_per_case            # 验证时也跑同样迭代数（更公平，但更慢）

    # ============ HH / DQN参数 ============
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B = max(5, int(0.5 * pop_size))
    n_elite = max(3, int(0.2 * pop_size))
    Ts = 1.0

    step_cfg = dict(
        alpha=0.1,
        beta=0.05,
        F=0.3,
        sigma_x=0.08,
        sigma_y=0.5,
        p_cross=0.2,
        lam_low=0.0, lam_high=0.2,
        mut_rate=0.05,
        price_mut_sigma=0.2,
        k_price=3,
        price_step_low=0.02,
        price_step_high=0.2
    )

    gamma = 0.95
    lr = 0.001
    batch_size = 256
    buffer_capacity = 20000
    warmup = 1000
    target_sync = 5
    grad_clip = 5.0
    improve_hist_len = 10
    reward_window_len = 100
    mem_window = 5
    op_mask = []   # 屏蔽算子：比如 [5] 等

    # ============ 初始化 state_dim ============
    np.random.seed(0)
    customer_coord, warehouse_coord, distribution_coord = case_generator(scale_people, warehouse_num)
    c2w_dist = calculate_distances(customer_coord, warehouse_coord)
    w2d_dist = calculate_distances(warehouse_coord, distribution_coord)
    c2d_time = calculate_times(speed, c2w_dist, w2d_dist)

    population = initialize_population(pop_size, warehouse_num)
    fitness_values = np.array([
        get_profit(w2d_dist, c2d_time, cost, ind["service"], ind["price"], loaded_model, load_scaler)
        for ind in population
    ], dtype=float)

    # 这里 action_dim = 6（按你当前脚本），如果你后面改回7，就改这里即可
    action_dim = 6
    op_reward_hist = [deque(maxlen=mem_window) for _ in range(action_dim)]
    op_success_hist = [deque(maxlen=mem_window) for _ in range(action_dim)]
    improve_hist = deque(maxlen=improve_hist_len)
    stagnation_len = 0
    last_action = None

    tmp_state = compute_state_vector(population, fitness_values,
                                     improve_hist, stagnation_len, last_action,
                                     op_reward_hist, op_success_hist, window=5)
    state_dim = int(tmp_state.shape[0])

    # ============ DQN init ============
    qnet = QNet(state_dim, action_dim=action_dim, hidden=128).to(device)
    qtar = QNet(state_dim, action_dim=action_dim, hidden=128).to(device)
    qtar.load_state_dict(qnet.state_dict())
    optim_q = optim.Adam(qnet.parameters(), lr=lr)
    replay = ReplayBuffer(capacity=buffer_capacity)

    rng = np.random.default_rng()

    # ============ 训练过程记录 ============
    train_metrics = {
        "global_updates": [],
        "td_abs_mean": [],
        "huber_loss": [],
    }

    val_history = {
        "cases_done": [],
        "val_mean": [],
        "val_std": [],
        "val_min": [],
        "val_max": [],
        "val_vals": [],  # list of arrays
    }

    # 全局更新步数（按“梯度更新次数”计）
    global_update_counter = 0

    # ============ 多case训练循环 ============
    for cid in range(num_cases):
        info = run_one_case_train(
            case_id=cid,
            warehouse_num=warehouse_num,
            scale_people=scale_people,
            speed=speed,
            cost=cost,
            loaded_model=loaded_model,
            load_scaler=load_scaler,
            pop_size=pop_size,
            iters_per_case=iters_per_case,
            qnet=qnet, qtar=qtar, optim_q=optim_q, replay=replay, device=device,
            B=B, n_elite=n_elite, Ts=Ts, step_cfg=step_cfg,
            gamma=gamma, batch_size=batch_size, warmup=warmup,
            target_sync=target_sync, grad_clip=grad_clip,
            improve_hist_len=improve_hist_len, reward_window_len=reward_window_len,
            mem_window=mem_window,
            op_mask=op_mask,
            rng=rng,
            train_metrics=train_metrics,
            global_step_base=global_update_counter
        )
        global_update_counter += int(info["updates_in_case"])

        if (cid + 1) % 10 == 0:
            print(f"[Train] case {cid+1}/{num_cases} | final_best={info['best']:.6f} | final_mean={info['mean']:.6f} | replay={len(replay)} | updates_total={global_update_counter}")

        # ====== 每训练 validate_every 个case，跑一次验证集 ======
        if ((cid + 1) % validate_every) == 0:
            val = evaluate_validation_set(
                seeds=val_seeds,
                warehouse_num=warehouse_num, scale_people=scale_people,
                speed=speed, cost=cost,
                loaded_model=loaded_model, load_scaler=load_scaler,
                pop_size=pop_size, iters=val_iters,
                qnet=qnet, device=device,
                B=B, n_elite=n_elite, Ts=Ts, step_cfg=step_cfg,
                improve_hist_len=improve_hist_len, mem_window=mem_window,
                op_mask=op_mask
            )
            val_history["cases_done"].append(cid + 1)
            val_history["val_mean"].append(val["mean"])
            val_history["val_std"].append(val["std"])
            val_history["val_min"].append(val["min"])
            val_history["val_max"].append(val["max"])
            val_history["val_vals"].append(val["vals"])

            print(f"[Val] after {cid+1} cases | mean={val['mean']:.6f} ± {val['std']:.6f} | min={val['min']:.6f} max={val['max']:.6f} | seeds={val_seeds}")

    # ============ 保存模型 ============
    save_dir = "saved_models"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"qnet-case{num_cases}-iter{iters_per_case}-lr{lr}.pt")

    ckpt = {
        "state_dim": state_dim,
        "action_dim": action_dim,
        "hidden": 128,
        "qnet_state_dict": qnet.state_dict(),
        "op_mask": op_mask,
        "warehouse_num": warehouse_num,
        "scale_people": scale_people,
        "pop_size": pop_size,
        "B": B,
        "n_elite": n_elite,
        "Ts": Ts,
        "step_cfg": step_cfg,
        "gamma": gamma,
    }
    torch.save(ckpt, save_path)
    print(f"[Save] DQN saved to: {save_path}")

    # ============ 保存/画图：收敛曲线（TD_abs_mean & HuberLoss） ============
    # 保存原始数据
    metrics_npz = os.path.join(save_dir, f"qnet-case{num_cases}-iter{iters_per_case}-lr{lr}.npz")
    np.savez(
        metrics_npz,
        global_updates=np.array(train_metrics["global_updates"], dtype=int),
        td_abs_mean=np.array(train_metrics["td_abs_mean"], dtype=float),
        huber_loss=np.array(train_metrics["huber_loss"], dtype=float),
        cases_done=np.array(val_history["cases_done"], dtype=int),
        val_mean=np.array(val_history["val_mean"], dtype=float),
        val_std=np.array(val_history["val_std"], dtype=float),
        val_min=np.array(val_history["val_min"], dtype=float),
        val_max=np.array(val_history["val_max"], dtype=float),
    )
    print(f"[Save] metrics saved to: {metrics_npz}")

    # 1) TD_abs_mean & HuberLoss
    g = np.array(train_metrics["global_updates"], dtype=float)
    td_abs = np.array(train_metrics["td_abs_mean"], dtype=float)
    hub = np.array(train_metrics["huber_loss"], dtype=float)

    # 平滑（滑动平均）
    td_s = moving_average(td_abs, window=200)
    hub_s = moving_average(hub, window=200)
    g_s = g[-len(td_s):] if len(td_s) > 0 else g

    plt.figure(figsize=(10, 4))
    if len(td_s) > 0:
        plt.plot(g_s, td_s)
        plt.title("Convergence: mean(|TD error|) (moving average window=200)")
    else:
        plt.plot(g, td_abs)
        plt.title("Convergence: mean(|TD error|)")
    plt.xlabel("Gradient update step")
    plt.ylabel("mean(|TD|)")
    plt.grid(True)
    td_fig = os.path.join(save_dir, "td_abs_mean_curve.png")
    plt.savefig(td_fig, dpi=300, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(10, 4))
    if len(hub_s) > 0:
        plt.plot(g_s, hub_s)
        plt.title("Convergence: Huber loss (moving average window=200)")
    else:
        plt.plot(g, hub)
        plt.title("Convergence: Huber loss")
    plt.xlabel("Gradient update step")
    plt.ylabel("Huber loss")
    plt.grid(True)
    hub_fig = os.path.join(save_dir, "huber_loss_curve.png")
    plt.savefig(hub_fig, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"[Save] td curve -> {td_fig}")
    print(f"[Save] huber curve -> {hub_fig}")

    # 2) 验证集利润曲线（mean±std）
    if len(val_history["cases_done"]) > 0:
        x = np.array(val_history["cases_done"], dtype=int)
        m = np.array(val_history["val_mean"], dtype=float)
        s = np.array(val_history["val_std"], dtype=float)

        plt.figure(figsize=(10, 4))
        plt.plot(x, m)
        plt.fill_between(x, m - s, m + s, alpha=0.2)
        plt.title("Validation profit (best-of-pop) on 5 fixed seeds: mean ± std")
        plt.xlabel("Trained cases")
        plt.ylabel("Best profit on validation cases")
        plt.grid(True)
        val_fig = os.path.join(save_dir, "validation_profit_curve.png")
        plt.savefig(val_fig, dpi=300, bbox_inches="tight")
        plt.show()

        print(f"[Save] val profit curve -> {val_fig}")


if __name__ == "__main__":
    main()
