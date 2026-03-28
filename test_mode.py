# test_hh_with_trained_dqn.py

from MapMessage import case_generator, calculate_distances, calculate_times, get_profit
import numpy as np
import joblib
import torch
import torch.nn as nn
from collections import deque
import matplotlib.pyplot as plt
from hh_dqn_utils import (
    initialize_population, safe_zscore, stable_softmax, weighted_sample_without_replacement,
    compute_state_vector, compute_elite_mean, apply_operator,
    QNet, ReplayBuffer, huber_loss
)
import time
import pandas as pd

# ============================================================
# 1) 复制你现有的所有函数/类（与训练脚本一致）：
#    initialize_population / clip_individual / ... / QNet /
#    apply_operator / compute_state_vector / compute_elite_mean
#    （此处略，直接从你原脚本粘贴）
# ============================================================

def sample_action_from_qnet(qnet, S_t, device, op_mask=None, temperature=1.0):
    with torch.no_grad():
        qs = qnet(torch.tensor(S_t, device=device).unsqueeze(0)).squeeze(0)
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
        action = int(torch.multinomial(prob, 1).item())
        # action = int(torch.argmax(qs).item())
        return action, prob.detach().cpu().numpy()


def run_hh(seed, ckpt, iteration):
    # -------- 固定随机种子：按你的要求 42 --------
    np.random.seed(seed)
    torch.manual_seed(seed)

    # -------- 读取模型 / scaler --------
    loaded_model = joblib.load('logit_model.joblib')
    load_scaler = joblib.load('logit_scaler.joblib')

    ckpt = torch.load("saved_models/qnet-case200-iter2000-lr0.001.pt", map_location="cpu")   # 这里要改调用模型的路径名

    warehouse_num = ckpt["warehouse_num"]
    scale_people = ckpt["scale_people"]
    pop_size = ckpt["pop_size"]
    B = ckpt["B"]
    n_elite = ckpt["n_elite"]
    Ts = ckpt["Ts"]
    step_cfg = ckpt["step_cfg"]
    gamma = ckpt["gamma"]
    op_mask = ckpt["op_mask"]

    # -------- 生成1个地图case（seed已固定为42）--------
    speed = {'veh_speed': 1, 'people_speed': 0.4}
    cost = {'c_fix': 100, 'c_veh': 0.02}

    customer_coord, warehouse_coord, distribution_coord = case_generator(scale_people, warehouse_num)
    c2w_dist = calculate_distances(customer_coord, warehouse_coord)
    w2d_dist = calculate_distances(warehouse_coord, distribution_coord)
    c2d_time = calculate_times(speed, c2w_dist, w2d_dist)

    t0 = time.perf_counter()

    # -------- 初始化种群 --------
    population = initialize_population(pop_size, warehouse_num)
    fitness_values = np.array([
        get_profit(w2d_dist, c2d_time, cost, ind["service"], ind["price"], loaded_model, load_scaler)
        for ind in population
    ], dtype=float)

    # -------- 恢复Q网络 --------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    qnet = QNet(ckpt["state_dim"], action_dim=ckpt["action_dim"], hidden=128).to(device)
    qnet.load_state_dict(ckpt["qnet_state_dict"])
    qnet.eval()

    # -------- 测试时的内部记忆（不训练，只用于构造状态）--------
    mem_window = 5
    improve_hist_len = 10
    op_reward_hist = [deque(maxlen=mem_window) for _ in range(6)]
    op_success_hist = [deque(maxlen=mem_window) for _ in range(6)]
    improve_hist = deque(maxlen=improve_hist_len)
    stagnation_len = 0
    last_action = None

    pbest_ind = [{"service": ind["service"].copy(), "price": ind["price"].copy()} for ind in population]
    pbest_fit = fitness_values.copy()
    last_delta = [{"service": np.zeros(warehouse_num), "price": np.zeros(warehouse_num)} for _ in range(pop_size)]

    history_best = []
    prob_history = np.zeros((iteration, 6), dtype=np.float32)

    rng = np.random.default_rng(42)

    # -------- HH 测试循环（不更新DQN参数）--------
    for it in range(iteration):
        elite_idx = np.argsort(-fitness_values)[:n_elite]
        elite_mean = compute_elite_mean(population, elite_idx)

        S_t = compute_state_vector(population, fitness_values,
                                   improve_hist, stagnation_len, last_action,
                                   op_reward_hist, op_success_hist, window=5)

        # 抽子群（一样）
        zfit, _, _ = safe_zscore(fitness_values)
        score = -zfit
        prob_bad = stable_softmax(score, T=Ts)
        batch_idx = weighted_sample_without_replacement(prob_bad, B)

        # 用训练好的DQN选择算子（概率采样）
        action, pvec = sample_action_from_qnet(qnet, S_t, device, op_mask=op_mask, temperature=1.0)
        prob_history[it, :] = pvec
        last_action = action

        mean_before = float(np.mean(fitness_values))
        best_before = float(np.max(fitness_values))
        gbest_ind = population[int(np.argmax(fitness_values))]

        # SA接受概率（保持与你测试想一致）
        def P_bad(t, tmax):
            return 0.20 - 0.19 * (t / max(tmax, 1))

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

        # 这里仍然更新“状态相关的历史”，但不用于训练，只为了让状态合理
        mean_after = float(np.mean(fitness_values))
        R_raw = (mean_after - mean_before) / (abs(mean_before) + 1e-8)
        improve_hist.append(R_raw)
        best_after = float(np.max(fitness_values))
        stagnation_len = 0 if best_after > best_before else stagnation_len + 1

        success_flag = 1.0 if R_raw > 0 else 0.0
        op_reward_hist[action].append(float(np.clip(R_raw, -1, 1)))
        op_success_hist[action].append(success_flag)

        history_best.append(float(np.max(fitness_values)))

    # -------- 输出 --------
    best_idx = int(np.argmax(fitness_values))
    best_ind = population[best_idx]
    print("[Test] Best fitness:", float(np.max(fitness_values)))

    return history_best, time.perf_counter() - t0


def main():
    case_num = 10
    seeds = list(range(0, case_num))
    warehouse_num = 30
    pop_size = 50
    iteration = 2000
    ckpt = torch.load("saved_models/qnet-case200-iter2000-lr0.001.pt", map_location="cpu")  # 这里要改调用模型的路径名

    history_best_total = np.zeros((case_num, iteration), dtype=np.float64)
    history_times = []

    for idx, seed in enumerate(seeds):
        history_best, cpu_time = run_hh(seed, ckpt, iteration)
        history_best_total[idx, :] = history_best
        history_times.append(cpu_time)

    df = pd.DataFrame(np.mean(history_best_total, 0), columns=["profit convergence"])
    df.to_excel("实验结果/hh_convergence.xlsx", index=False)
    # ---- 收敛曲线 ----
    plt.figure(figsize=(10, 3))
    plt.plot(np.mean(history_best_total, 0), label="Best")
    plt.title("HH Convergence")
    plt.xlabel("Iteration")
    plt.ylabel("Fitness (Profit)")
    plt.grid(True)
    plt.legend()
    plt.show()

    print(np.mean(history_times))




if __name__ == "__main__":
    main()
