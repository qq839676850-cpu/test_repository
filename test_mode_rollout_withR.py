# test_hh_with_trained_dqn.py
# 1-step rollout policy with reward+gamma*maxQ
# 直接复制粘贴可运行（假设 MapMessage.py / hh_dqn_utils.py / saved_models/*.pt 路径都正确）

from MapMessage import case_generator, calculate_distances, calculate_times, get_profit
import numpy as np
import joblib
import torch
from collections import deque
import matplotlib.pyplot as plt
from hh_dqn_utils import (
    initialize_population, safe_zscore, stable_softmax, weighted_sample_without_replacement,
    compute_state_vector, compute_elite_mean, apply_operator,
    QNet
)
import time
import pandas as pd
import copy


# ============================================================
# 0) 小工具：深拷贝“状态”（population/pbest/last_delta等）
# ============================================================
def deepcopy_population(population):
    return [{"service": ind["service"].copy(), "price": ind["price"].copy()} for ind in population]

def deepcopy_pbest(pbest_ind):
    return [{"service": ind["service"].copy(), "price": ind["price"].copy()} for ind in pbest_ind]

def deepcopy_last_delta(last_delta):
    return [{"service": d["service"].copy(), "price": d["price"].copy()} for d in last_delta]

def deepcopy_hist_list_of_deques(lst):
    return [deque(d, maxlen=d.maxlen) for d in lst]


# ============================================================
# 1) 计算 max_a Q(s, a)，支持 op_mask
# ============================================================
def max_q_value(qnet, S, device, op_mask=None):
    with torch.no_grad():
        qs = qnet(torch.tensor(S, device=device).unsqueeze(0)).squeeze(0)  # [A]
        qs = qs.clone()
        if op_mask is not None and len(op_mask) > 0:
            qs[op_mask] = -1e9
        return float(torch.max(qs).item())


# ============================================================
# 2) rollout 一步：给定动作 action，在“复制环境”里跑一轮更新得到 s2，并返回
#    score(a) = r(a) + gamma * max_a' Q(s2, a')
#
# 注意：
# - “跑一轮”指：对子群 batch_idx 应用算子 + SA 接受（与你验证阶段一致）
# - r(a) 这里用你验证阶段同款 R_raw（mean 改善率），并按你存历史的方式 clip 到 [-1,1]
#   你如果更想用 clip 后的 R_raw（或别的），改这里一行即可。
# ============================================================
def rollout_one_step_score(
    action,
    population, fitness_values,
    pbest_ind, pbest_fit, last_delta,
    improve_hist, stagnation_len, last_action,
    op_reward_hist, op_success_hist,
    batch_idx, elite_mean, gbest_ind,
    w2d_dist, c2d_time, cost, loaded_model, load_scaler,
    step_cfg,
    qnet, device, op_mask,
    it, iteration,
    rng,
    gamma,
    mem_window=5, improve_hist_len=10
):
    # ---------- 复制一份环境 ----------
    pop = deepcopy_population(population)
    fit = fitness_values.copy()

    pb_ind = deepcopy_pbest(pbest_ind)
    pb_fit = pbest_fit.copy()

    ld = deepcopy_last_delta(last_delta)

    imp_hist = deque(improve_hist, maxlen=improve_hist_len)
    stag_len = int(stagnation_len)
    last_a = last_action

    op_r_hist = deepcopy_hist_list_of_deques(op_reward_hist)
    op_s_hist = deepcopy_hist_list_of_deques(op_success_hist)

    # ---------- 本轮 SA 接受概率 ----------
    def P_bad(t, tmax):
        return 0.20 - 0.19 * (t / max(tmax, 1))

    mean_before = float(np.mean(fit))
    best_before = float(np.max(fit))

    # ---------- 执行动作：对子群 batch_idx 更新 ----------
    for idx in batch_idx:
        idx = int(idx)
        parent_fit = float(fit[idx])

        cand, delta = apply_operator(
            action, idx, pop, fit,
            gbest_ind, elite_mean, pb_ind, ld,
            step_cfg, rng
        )

        cand_fit = float(get_profit(
            w2d_dist, c2d_time, cost,
            cand["service"], cand["price"],
            loaded_model, load_scaler
        ))

        if cand_fit >= parent_fit:
            accept = True
        else:
            accept = (rng.random() < P_bad(it, iteration))

        if accept:
            pop[idx] = cand
            fit[idx] = cand_fit
            ld[idx] = delta

            if cand_fit > pb_fit[idx]:
                pb_fit[idx] = cand_fit
                pb_ind[idx] = {"service": cand["service"].copy(), "price": cand["price"].copy()}
        else:
            ld[idx]["service"].fill(0.0)
            ld[idx]["price"].fill(0.0)

    # ---------- 即时奖励 r(a)（与你验证阶段一致的 R_raw） ----------
    mean_after = float(np.mean(fit))
    R_raw = (mean_after - mean_before) / (abs(mean_before) + 1e-8)

    # 这里的“奖励加进去” = 你说的 rollout 一步奖励
    # 为了和你后面状态记忆一致，这里也按验证阶段写历史时的口径 clip 到 [-1,1]
    r_immediate = float(np.clip(R_raw, -1.0, 1.0))

    # ---------- 更新“状态相关历史”（与你验证阶段一致） ----------
    imp_hist.append(R_raw)

    best_after = float(np.max(fit))
    stag_len = 0 if best_after > best_before else stag_len + 1

    success_flag = 1.0 if R_raw > 0 else 0.0
    op_r_hist[action].append(r_immediate)
    op_s_hist[action].append(success_flag)

    # next state's last_action = 当前 action（关键）
    last_a = action

    # ---------- 构造 s2 ----------
    S_t1 = compute_state_vector(
        pop, fit,
        imp_hist, stag_len, last_a,
        op_r_hist, op_s_hist, window=5
    )

    # ---------- 未来价值：gamma * maxQ(s2) ----------
    v_future = max_q_value(qnet, S_t1, device, op_mask=op_mask)

    # ---------- 组合：r + gamma * maxQ ----------
    score = r_immediate + float(gamma) * v_future
    return score


# ============================================================
# 3) run_hh：把“动作选择”改成 1-step rollout with reward
# ============================================================
def run_hh(seed, ckpt_path, iteration):
    np.random.seed(seed)
    torch.manual_seed(seed)

    loaded_model = joblib.load('logit_model.joblib')
    load_scaler = joblib.load('logit_scaler.joblib')

    ckpt = torch.load(ckpt_path, map_location="cpu")

    warehouse_num = ckpt["warehouse_num"]
    scale_people = ckpt["scale_people"]
    pop_size = ckpt["pop_size"]
    B = ckpt["B"]
    n_elite = ckpt["n_elite"]
    Ts = ckpt["Ts"]
    step_cfg = ckpt["step_cfg"]
    op_mask = ckpt.get("op_mask", [])
    action_dim = ckpt["action_dim"]
    gamma = ckpt["gamma"]

    speed = {'veh_speed': 1, 'people_speed': 0.4}
    cost = {'c_fix': 100, 'c_veh': 0.02}

    customer_coord, warehouse_coord, distribution_coord = case_generator(scale_people, warehouse_num)
    c2w_dist = calculate_distances(customer_coord, warehouse_coord)
    w2d_dist = calculate_distances(warehouse_coord, distribution_coord)
    c2d_time = calculate_times(speed, c2w_dist, w2d_dist)

    t0 = time.perf_counter()

    # 初始种群
    population = initialize_population(pop_size, warehouse_num)
    fitness_values = np.array([
        get_profit(w2d_dist, c2d_time, cost, ind["service"], ind["price"], loaded_model, load_scaler)
        for ind in population
    ], dtype=float)

    # Q网络
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    qnet = QNet(ckpt["state_dim"], action_dim=action_dim, hidden=128).to(device)
    qnet.load_state_dict(ckpt["qnet_state_dict"])
    qnet.eval()

    # 内部记忆（只为了构造状态）
    mem_window = 5
    improve_hist_len = 10
    op_reward_hist = [deque(maxlen=mem_window) for _ in range(action_dim)]
    op_success_hist = [deque(maxlen=mem_window) for _ in range(action_dim)]
    improve_hist = deque(maxlen=improve_hist_len)
    stagnation_len = 0
    last_action = None

    pbest_ind = [{"service": ind["service"].copy(), "price": ind["price"].copy()} for ind in population]
    pbest_fit = fitness_values.copy()
    last_delta = [{"service": np.zeros(warehouse_num), "price": np.zeros(warehouse_num)} for _ in range(pop_size)]

    history_best = []

    # rng 用 seed，保证每个 case 可复现
    rng = np.random.default_rng(seed)

    # ------------- 主循环 -------------
    for it in range(iteration):
        elite_idx = np.argsort(-fitness_values)[:n_elite]
        elite_mean = compute_elite_mean(population, elite_idx)

        # 当前状态（其实 rollout 选择不直接用，但你环境里需要维护这些记忆）
        _ = compute_state_vector(
            population, fitness_values,
            improve_hist, stagnation_len, last_action,
            op_reward_hist, op_success_hist, window=5
        )

        # 抽子群（只抽一次，rollout 时所有动作共用同一批 idx）
        zfit, _, _ = safe_zscore(fitness_values)
        score_bad = -zfit
        prob_bad = stable_softmax(score_bad, T=Ts)
        batch_idx = weighted_sample_without_replacement(prob_bad, B)

        # 本轮 gbest（rollout 时所有动作共用同一个 gbest）
        gbest_ind = population[int(np.argmax(fitness_values))]

        # ========= rollout 动作选择（score = r + gamma*maxQ）=========
        # 为保证“所有动作在同一随机条件下可比”：
        # - 保存 rng_state
        # - 每个动作评估从同一个 rng_state 起步
        rng_state = copy.deepcopy(rng.bit_generator.state)

        action_scores = np.full(action_dim, -1e18, dtype=np.float64)
        for a in range(action_dim):
            if op_mask is not None and len(op_mask) > 0 and (a in op_mask):
                continue

            rng_a = np.random.default_rng()
            rng_a.bit_generator.state = copy.deepcopy(rng_state)

            s = rollout_one_step_score(
                action=a,
                population=population,
                fitness_values=fitness_values,
                pbest_ind=pbest_ind,
                pbest_fit=pbest_fit,
                last_delta=last_delta,
                improve_hist=improve_hist,
                stagnation_len=stagnation_len,
                last_action=last_action,
                op_reward_hist=op_reward_hist,
                op_success_hist=op_success_hist,
                batch_idx=batch_idx,
                elite_mean=elite_mean,
                gbest_ind=gbest_ind,
                w2d_dist=w2d_dist,
                c2d_time=c2d_time,
                cost=cost,
                loaded_model=loaded_model,
                load_scaler=load_scaler,
                step_cfg=step_cfg,
                qnet=qnet,
                device=device,
                op_mask=op_mask,
                it=it,
                iteration=iteration,
                rng=rng_a,
                gamma=gamma,
                mem_window=mem_window,
                improve_hist_len=improve_hist_len
            )
            action_scores[a] = s

        action = int(np.argmax(action_scores))

        # ========= 真正执行本轮（把 rng 回到同一个 rng_state，使随机轨迹与评估一致）=========
        rng.bit_generator.state = copy.deepcopy(rng_state)

        mean_before = float(np.mean(fitness_values))
        best_before = float(np.max(fitness_values))

        def P_bad(t, tmax):
            return 0.20 - 0.19 * (t / max(tmax, 1))

        for idx in batch_idx:
            idx = int(idx)
            parent_fit = float(fitness_values[idx])

            cand, delta = apply_operator(
                action, idx, population, fitness_values,
                gbest_ind, elite_mean, pbest_ind, last_delta,
                step_cfg, rng
            )

            cand_fit = float(get_profit(
                w2d_dist, c2d_time, cost,
                cand["service"], cand["price"],
                loaded_model, load_scaler
            ))

            if cand_fit >= parent_fit:
                accept = True
            else:
                accept = (rng.random() < P_bad(it, iteration))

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

        # 更新状态历史（与你原验证一致）
        mean_after = float(np.mean(fitness_values))
        R_raw = (mean_after - mean_before) / (abs(mean_before) + 1e-8)
        improve_hist.append(R_raw)

        best_after = float(np.max(fitness_values))
        stagnation_len = 0 if best_after > best_before else stagnation_len + 1

        success_flag = 1.0 if R_raw > 0 else 0.0
        op_reward_hist[action].append(float(np.clip(R_raw, -1, 1)))
        op_success_hist[action].append(success_flag)

        last_action = action

        history_best.append(float(np.max(fitness_values)))

    print("[Test] Best fitness:", float(np.max(fitness_values)))
    return history_best, time.perf_counter() - t0


def main():
    # 你自己控制要跑多少个 seed
    case_num = 1
    seeds = [42]  # 或 list(range(0, case_num))

    iteration = 2000
    ckpt_path = "saved_models/qnet-case200-iter2000-lr0.001.pt"

    history_best_total = np.zeros((case_num, iteration), dtype=np.float64)
    history_times = []

    for idx, seed in enumerate(seeds):
        history_best, cpu_time = run_hh(seed, ckpt_path, iteration)
        history_best_total[idx, :] = history_best
        history_times.append(cpu_time)

    mean_curve = np.mean(history_best_total, axis=0)

    # 导出excel
    df = pd.DataFrame(mean_curve, columns=["profit convergence"])
    df.to_excel("实验结果/hh_convergence.xlsx", index=False)

    # 画图
    plt.figure(figsize=(10, 3))
    plt.plot(mean_curve, label="Best-of-pop (mean over seeds)")
    plt.title("HH Convergence (1-step rollout: r + gamma*maxQ)")
    plt.xlabel("Iteration")
    plt.ylabel("Fitness (Profit)")
    plt.grid(True)
    plt.legend()
    plt.show()

    print("Mean CPU time over seeds:", float(np.mean(history_times)))


if __name__ == "__main__":
    main()
