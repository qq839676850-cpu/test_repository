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
import os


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


def compute_open_site_avg_delivery_price(best_service, best_price):
    """
    计算“已开启站点的平均配送费用（配送定价）”。

    定义：
    - service > 0.5 的站点视为“开启站点”
    - 对这些开启站点对应的 price 取平均
    - 这里的“费用”是消费者视角下的配送收费，而非服务提供方成本
    """
    service_arr = np.asarray(best_service)
    price_arr = np.asarray(best_price)

    open_mask = service_arr > 0.5
    open_num = int(np.sum(open_mask))

    if open_num == 0:
        return 0.0

    avg_delivery_price = float(np.mean(price_arr[open_mask]))
    return avg_delivery_price


def run_hh(seed, ckpt, iteration, c_veh_value):
    # -------- 固定随机种子 --------
    np.random.seed(seed)
    torch.manual_seed(seed)

    # -------- 读取模型 / scaler --------
    loaded_model = joblib.load('logit_model.joblib')
    load_scaler = joblib.load('logit_scaler.joblib')

    ckpt = torch.load("saved_models/qnet-case200-iter2000-lr0.001.pt", map_location="cpu")

    warehouse_num = ckpt["warehouse_num"]
    scale_people = ckpt["scale_people"]
    pop_size = ckpt["pop_size"]
    B = ckpt["B"]
    n_elite = ckpt["n_elite"]
    Ts = ckpt["Ts"]
    step_cfg = ckpt["step_cfg"]
    gamma = ckpt["gamma"]
    op_mask = ckpt["op_mask"]

    # -------- 参数设置：固定 c_fix，改变 c_veh --------
    speed = {'veh_speed': 1, 'people_speed': 0.4}
    cost = {'c_fix': 100, 'c_veh': c_veh_value}

    # -------- 生成1个地图case（由seed控制，可复现）--------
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

    rng = np.random.default_rng(seed)

    # -------- HH 测试循环（不更新DQN参数）--------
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

        # 用训练好的DQN选择算子
        action, pvec = sample_action_from_qnet(qnet, S_t, device, op_mask=op_mask, temperature=1.0)
        prob_history[it, :] = pvec
        last_action = action

        mean_before = float(np.mean(fitness_values))
        best_before = float(np.max(fitness_values))
        gbest_ind = population[int(np.argmax(fitness_values))]

        # SA接受概率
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
                    pbest_ind[idx] = {
                        "service": cand["service"].copy(),
                        "price": cand["price"].copy()
                    }
            else:
                last_delta[idx]["service"].fill(0.0)
                last_delta[idx]["price"].fill(0.0)

        # 更新状态历史（仅用于构造状态）
        mean_after = float(np.mean(fitness_values))
        R_raw = (mean_after - mean_before) / (abs(mean_before) + 1e-8)
        improve_hist.append(R_raw)

        best_after = float(np.max(fitness_values))
        stagnation_len = 0 if best_after > best_before else stagnation_len + 1

        success_flag = 1.0 if R_raw > 0 else 0.0
        op_reward_hist[action].append(float(np.clip(R_raw, -1, 1)))
        op_success_hist[action].append(success_flag)

        history_best.append(float(np.max(fitness_values)))

    # -------- 最优解与指标统计 --------
    best_idx = int(np.argmax(fitness_values))
    best_ind = population[best_idx]
    best_profit = float(fitness_values[best_idx])

    # 站点开启个数
    open_num = int(np.sum(np.asarray(best_ind["service"]) > 0.5))

    # 已开启站点平均配送定价（消费者视角）
    avg_open_site_delivery_price = compute_open_site_avg_delivery_price(
        best_ind["service"], best_ind["price"]
    )

    print(
        f"[Test] seed={seed}, c_veh={c_veh_value:.4f}, "
        f"best_profit={best_profit:.6f}, open_num={open_num}, "
        f"avg_open_site_delivery_price={avg_open_site_delivery_price:.6f}"
    )

    return {
        "history_best": history_best,
        "cpu_time": time.perf_counter() - t0,
        "best_profit": best_profit,
        "open_num": open_num,
        "avg_open_site_delivery_price": avg_open_site_delivery_price
    }


def main():
    # =======================
    # 敏感性分析设置
    # =======================
    case_num = 10
    seeds = list(range(case_num))
    iteration = 2000

    # c_veh: 0.0025, 0.0050, ..., 0.0400
    veh_cost_list = [0.025, 0.050, 0.075, 0.100, 0.125, 0.150, 0.175, 0.200,
                     0.225, 0.250, 0.275, 0.300, 0.325, 0.350, 0.375, 0.400]

    ckpt = torch.load("saved_models/qnet-case200-iter2000-lr0.001.pt", map_location="cpu")

    summary_rows = []
    detail_rows = []

    for c_veh_value in veh_cost_list:
        print("=" * 80)
        print(f"开始分析单位运输成本 c_veh = {c_veh_value:.4f}")

        profits = []
        open_nums = []
        avg_open_site_delivery_prices = []
        history_times = []

        history_best_total = np.zeros((case_num, iteration), dtype=np.float64)

        for idx, seed in enumerate(seeds):
            result = run_hh(seed, ckpt, iteration, c_veh_value)

            history_best_total[idx, :] = result["history_best"]
            history_times.append(result["cpu_time"])
            profits.append(result["best_profit"])
            open_nums.append(result["open_num"])
            avg_open_site_delivery_prices.append(result["avg_open_site_delivery_price"])

            detail_rows.append({
                "c_veh": c_veh_value,
                "seed": seed,
                "best_profit": result["best_profit"],
                "open_num": result["open_num"],
                "avg_open_site_delivery_price": result["avg_open_site_delivery_price"],
                "cpu_time": result["cpu_time"]
            })

        mean_profit = float(np.mean(profits))
        mean_open_num = float(np.mean(open_nums))
        mean_avg_open_site_delivery_price = float(np.mean(avg_open_site_delivery_prices))
        mean_cpu_time = float(np.mean(history_times))

        summary_rows.append({
            "c_veh": c_veh_value,
            "mean_profit": mean_profit,
            "mean_open_num": mean_open_num,
            "mean_avg_open_site_delivery_price": mean_avg_open_site_delivery_price,
            "mean_cpu_time": mean_cpu_time
        })

        print(
            f"[Summary] c_veh={c_veh_value:.4f} | "
            f"mean_profit={mean_profit:.6f}, "
            f"mean_open_num={mean_open_num:.6f}, "
            f"mean_avg_open_site_delivery_price={mean_avg_open_site_delivery_price:.6f}, "
            f"mean_cpu_time={mean_cpu_time:.6f}"
        )

    # =======================
    # 输出 Excel
    # =======================
    os.makedirs("results", exist_ok=True)

    df_summary = pd.DataFrame(summary_rows)
    df_detail = pd.DataFrame(detail_rows)

    save_path = "实验结果/vehcost_sensity.xlsx"
    with pd.ExcelWriter(save_path, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="summary", index=False)
        df_detail.to_excel(writer, sheet_name="detail", index=False)

    print(f"\n结果已保存到: {save_path}")


if __name__ == "__main__":
    main()
