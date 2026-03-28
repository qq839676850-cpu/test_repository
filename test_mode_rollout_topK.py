# test_hh_with_trained_dqn_topk_rollout.py

from MapMessage import case_generator, calculate_distances, calculate_times, get_profit
import numpy as np
import joblib
import torch
import matplotlib.pyplot as plt
from collections import deque
import time
import pandas as pd

from hh_dqn_utils import (
    initialize_population, safe_zscore, stable_softmax, weighted_sample_without_replacement,
    compute_state_vector, compute_elite_mean, apply_operator,
    QNet
)

import copy


# ============================================================
# 1) 基础：按概率采样（保留，用于记录prob_history）
# ============================================================
def sample_prob_from_qnet(qnet, S_t, device, op_mask=None, temperature=1.0):
    with torch.no_grad():
        qs = qnet(torch.tensor(S_t, device=device).unsqueeze(0)).squeeze(0)  # [A]
        qs = qs.clone()
        if op_mask is not None and len(op_mask) > 0:
            qs[op_mask] = -1e9
        prob = torch.softmax(qs / max(temperature, 1e-8), dim=0)
        if (not torch.isfinite(prob).all()) or float(prob.sum()) <= 1e-12:
            valid = torch.ones_like(prob, dtype=torch.bool)
            if op_mask is not None and len(op_mask) > 0:
                valid[op_mask] = False
            prob = valid.float()
            prob = prob / prob.sum()
        return prob.detach().cpu().numpy()


# ============================================================
# 2) rollout 需要的克隆工具：保证“虚拟执行”不污染真实状态
# ============================================================
def _clone_hist_deques(op_reward_hist, op_success_hist, improve_hist):
    op_reward_hist_c = [deque(list(d), maxlen=d.maxlen) for d in op_reward_hist]
    op_success_hist_c = [deque(list(d), maxlen=d.maxlen) for d in op_success_hist]
    improve_hist_c = deque(list(improve_hist), maxlen=improve_hist.maxlen)
    return op_reward_hist_c, op_success_hist_c, improve_hist_c


def _clone_population_structs(population, pbest_ind, last_delta):
    pop_c = [{"service": ind["service"].copy(), "price": ind["price"].copy()} for ind in population]
    pbest_c = [{"service": ind["service"].copy(), "price": ind["price"].copy()} for ind in pbest_ind]
    last_delta_c = [{"service": d["service"].copy(), "price": d["price"].copy()} for d in last_delta]
    return pop_c, pbest_c, last_delta_c


# ============================================================
# 3) rollout：执行“某个动作 action 的一步更新”，然后取 next_state 的 maxQ
# ============================================================
def rollout_one_step_maxq(
    action,
    population, fitness_values,
    pbest_ind, pbest_fit, last_delta,
    improve_hist, stagnation_len, last_action,
    op_reward_hist, op_success_hist,
    batch_idx,
    # 环境/参数
    w2d_dist, c2d_time, cost, loaded_model, load_scaler,
    elite_mean, step_cfg,
    qnet, device, op_mask,
    it, iteration,
    rng_roll
):
    # ---- 克隆会被改写的结构 ----
    pop_c, pbest_c, last_delta_c = _clone_population_structs(population, pbest_ind, last_delta)
    fit_c = fitness_values.copy()
    pbest_fit_c = pbest_fit.copy()
    op_reward_hist_c, op_success_hist_c, improve_hist_c = _clone_hist_deques(op_reward_hist, op_success_hist, improve_hist)
    stagnation_len_c = int(stagnation_len)

    # ---- rollout：执行一次子群更新（与真实循环一致） ----
    mean_before = float(np.mean(fit_c))
    best_before = float(np.max(fit_c))
    gbest_ind = pop_c[int(np.argmax(fit_c))]

    def P_bad(t, tmax):
        return 0.20 - 0.19 * (t / max(tmax, 1))

    for idx in batch_idx:
        idx = int(idx)
        parent_fit = float(fit_c[idx])

        cand, delta = apply_operator(
            action, idx, pop_c, fit_c,
            gbest_ind, elite_mean, pbest_c, last_delta_c,
            step_cfg, rng_roll
        )

        cand_fit = float(get_profit(
            w2d_dist, c2d_time, cost,
            cand["service"], cand["price"],
            loaded_model, load_scaler
        ))

        if cand_fit >= parent_fit:
            accept = True
        else:
            accept = (rng_roll.random() < P_bad(it, iteration))

        if accept:
            pop_c[idx] = cand
            fit_c[idx] = cand_fit
            last_delta_c[idx] = delta
            if cand_fit > pbest_fit_c[idx]:
                pbest_fit_c[idx] = cand_fit
                pbest_c[idx] = {"service": cand["service"].copy(), "price": cand["price"].copy()}
        else:
            last_delta_c[idx]["service"].fill(0.0)
            last_delta_c[idx]["price"].fill(0.0)

    # ---- rollout：更新“状态相关历史”（与你验证一致） ----
    mean_after = float(np.mean(fit_c))
    R_raw = (mean_after - mean_before) / (abs(mean_before) + 1e-8)
    improve_hist_c.append(R_raw)

    best_after = float(np.max(fit_c))
    stagnation_len_c = 0 if best_after > best_before else (stagnation_len_c + 1)

    success_flag = 1.0 if R_raw > 0 else 0.0
    op_reward_hist_c[action].append(float(np.clip(R_raw, -1, 1)))
    op_success_hist_c[action].append(success_flag)

    # next state：last_action 用当前 action
    S_t1 = compute_state_vector(
        pop_c, fit_c,
        improve_hist_c, stagnation_len_c, action,
        op_reward_hist_c, op_success_hist_c, window=5
    )

    # ---- 计算 maxQ(next_state) ----
    with torch.no_grad():
        q_next = qnet(torch.tensor(S_t1, device=device).unsqueeze(0)).squeeze(0)
        q_next = q_next.clone()
        if op_mask is not None and len(op_mask) > 0:
            q_next[op_mask] = -1e9
        score = float(torch.max(q_next).item())

    return score


# ============================================================
# 4) Top-K rollout：先取TopK候选动作，再对每个候选做rollout，用maxQ(s')评分
# ============================================================
def select_action_topk_rollout(
    qnet, S_t, device,
    population, fitness_values,
    pbest_ind, pbest_fit, last_delta,
    improve_hist, stagnation_len, last_action,
    op_reward_hist, op_success_hist,
    batch_idx,
    # 环境/参数
    w2d_dist, c2d_time, cost, loaded_model, load_scaler,
    elite_mean, step_cfg,
    it, iteration,
    op_mask=None,
    topk=2,
    temperature=1.0
):
    with torch.no_grad():
        qs = qnet(torch.tensor(S_t, device=device).unsqueeze(0)).squeeze(0)  # [A]
        qs = qs.clone()
        if op_mask is not None and len(op_mask) > 0:
            qs[op_mask] = -1e9

        A = int(qs.shape[0])
        k = int(min(max(1, topk), A))
        topk_actions = torch.topk(qs, k=k).indices.detach().cpu().numpy().tolist()

    scores = []
    for a in topk_actions:
        # 每个候选动作用独立rng，避免污染真实rng并保证可复现
        rng_roll = np.random.default_rng(int(10_000_000 + 1_000 * it + 17 * int(a)))
        sc = rollout_one_step_maxq(
            action=int(a),
            population=population, fitness_values=fitness_values,
            pbest_ind=pbest_ind, pbest_fit=pbest_fit, last_delta=last_delta,
            improve_hist=improve_hist, stagnation_len=stagnation_len, last_action=last_action,
            op_reward_hist=op_reward_hist, op_success_hist=op_success_hist,
            batch_idx=batch_idx,
            w2d_dist=w2d_dist, c2d_time=c2d_time, cost=cost,
            loaded_model=loaded_model, load_scaler=load_scaler,
            elite_mean=elite_mean, step_cfg=step_cfg,
            qnet=qnet, device=device, op_mask=op_mask,
            it=it, iteration=iteration,
            rng_roll=rng_roll
        )
        scores.append(sc)

    best_j = int(np.argmax(scores))
    chosen_action = int(topk_actions[best_j])
    return chosen_action, topk_actions, scores


# ============================================================
# 5) 单个seed运行HH（动作选择：Top-K rollout）
# ============================================================
def run_hh(seed, ckpt_path, iteration, topk=2):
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
    op_mask = ckpt["op_mask"]
    action_dim = ckpt["action_dim"]
    state_dim = ckpt["state_dim"]

    speed = {'veh_speed': 1, 'people_speed': 0.4}
    cost = {'c_fix': 100, 'c_veh': 0.02}

    customer_coord, warehouse_coord, distribution_coord = case_generator(scale_people, warehouse_num)
    c2w_dist = calculate_distances(customer_coord, warehouse_coord)
    w2d_dist = calculate_distances(warehouse_coord, distribution_coord)
    c2d_time = calculate_times(speed, c2w_dist, w2d_dist)

    t0 = time.perf_counter()

    population = initialize_population(pop_size, warehouse_num)
    fitness_values = np.array([
        get_profit(w2d_dist, c2d_time, cost, ind["service"], ind["price"], loaded_model, load_scaler)
        for ind in population
    ], dtype=float)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    qnet = QNet(state_dim, action_dim=action_dim, hidden=128).to(device)
    qnet.load_state_dict(ckpt["qnet_state_dict"])
    qnet.eval()

    # 内部记忆（用于构造状态）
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
    prob_history = np.zeros((iteration, action_dim), dtype=np.float32)

    rng = np.random.default_rng(seed)

    # -------- HH loop --------
    for it in range(iteration):
        elite_idx = np.argsort(-fitness_values)[:n_elite]
        elite_mean = compute_elite_mean(population, elite_idx)

        S_t = compute_state_vector(
            population, fitness_values,
            improve_hist, stagnation_len, last_action,
            op_reward_hist, op_success_hist, window=5
        )

        # 抽子群
        zfit, _, _ = safe_zscore(fitness_values)
        score = -zfit
        prob_bad = stable_softmax(score, T=Ts)
        batch_idx = weighted_sample_without_replacement(prob_bad, B)

        # 记录原始prob（仅用于画曲线/可视化）
        prob_history[it, :] = sample_prob_from_qnet(qnet, S_t, device, op_mask=op_mask, temperature=1.0)

        # ===== Top-K one-step rollout 选动作 =====
        action, cand_actions, cand_scores = select_action_topk_rollout(
            qnet=qnet, S_t=S_t, device=device,
            population=population, fitness_values=fitness_values,
            pbest_ind=pbest_ind, pbest_fit=pbest_fit, last_delta=last_delta,
            improve_hist=improve_hist, stagnation_len=stagnation_len, last_action=last_action,
            op_reward_hist=op_reward_hist, op_success_hist=op_success_hist,
            batch_idx=batch_idx,
            w2d_dist=w2d_dist, c2d_time=c2d_time, cost=cost,
            loaded_model=loaded_model, load_scaler=load_scaler,
            elite_mean=elite_mean, step_cfg=step_cfg,
            it=it, iteration=iteration,
            op_mask=op_mask, topk=topk, temperature=1.0
        )
        last_action = action

        # ===== 真正执行 action（和你原逻辑一致）=====
        mean_before = float(np.mean(fitness_values))
        best_before = float(np.max(fitness_values))
        gbest_ind = population[int(np.argmax(fitness_values))]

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

        # 更新状态相关历史（与你原验证一致）
        mean_after = float(np.mean(fitness_values))
        R_raw = (mean_after - mean_before) / (abs(mean_before) + 1e-8)
        improve_hist.append(R_raw)

        best_after = float(np.max(fitness_values))
        stagnation_len = 0 if best_after > best_before else stagnation_len + 1

        success_flag = 1.0 if R_raw > 0 else 0.0
        op_reward_hist[action].append(float(np.clip(R_raw, -1, 1)))
        op_success_hist[action].append(success_flag)

        history_best.append(float(np.max(fitness_values)))

        if (it + 1) % 200 == 0:
            print(f"[Seed {seed}] iter {it+1}/{iteration} | best={history_best[-1]:.6f} | action={action} | cand={cand_actions} | score={np.round(cand_scores,3)}")

    return history_best, time.perf_counter() - t0


# ============================================================
# 6) 多seed平均收敛曲线
# ============================================================
def main():
    case_num = 1
    # seeds = list(range(0, case_num))
    seeds = [42]

    iteration = 4000
    TOPK = 3  # <<< 你要的Top-K rollout

    ckpt_path = "saved_models/qnet-case200-iter2000-lr0.001.pt"

    history_best_total = np.zeros((case_num, iteration), dtype=np.float64)
    history_times = []

    for idx, seed in enumerate(seeds):
        history_best, cpu_time = run_hh(seed, ckpt_path, iteration, topk=TOPK)
        history_best_total[idx, :] = history_best
        history_times.append(cpu_time)

    mean_curve = np.mean(history_best_total, axis=0)
    std_curve = np.std(history_best_total, axis=0)

    # 导出excel
    df = pd.DataFrame({
        "iter": np.arange(1, iteration + 1, dtype=int),
        "profit_mean": mean_curve,
        "profit_std": std_curve,
    })
    out_xlsx = "实验结果/hh_convergence_topk_rollout.xlsx"
    df.to_excel(out_xlsx, index=False)
    print(f"[Save] {out_xlsx}")

    # 画图
    plt.figure(figsize=(10, 3))
    plt.plot(mean_curve, label=f"Best(mean) TopK={TOPK}")
    plt.title("HH Convergence (Top-K one-step rollout)")
    plt.xlabel("Iteration")
    plt.ylabel("Fitness (Profit)")
    plt.grid(True)
    plt.legend()
    plt.show()

    print("[Time] avg seconds =", float(np.mean(history_times)))


if __name__ == "__main__":
    main()
