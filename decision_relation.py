# decision_relation_analysis_rehh.py

import os
import time
from collections import deque

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
from sklearn.cluster import KMeans

from hh_dqn_utils import (
    initialize_population, safe_zscore, stable_softmax, weighted_sample_without_replacement,
    compute_state_vector, compute_elite_mean, apply_operator,
    QNet, ReplayBuffer, huber_loss
)

# ============================================================
# 1. 将 MapMessage.py 合并到本文件
# ============================================================

def case_generator(scale_people, warehouse_num):
    """
    生成一个在 [0,1]×[0,1] 内的城市空间：
    - 按高中低密度区域生成客户点
    - 用 KMeans 聚类生成前置仓位置
    - 在远离城市中心的低密度区域附近生成郊区大仓
    """
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    high = 90 * scale_people
    mid = 60 * scale_people
    low = 30 * scale_people

    regions = [
        {"type": "high", "count": high},
        {"type": "high", "count": high},
        {"type": "high", "count": high},
        {"type": "medium", "count": mid},
        {"type": "medium", "count": mid},
        {"type": "medium", "count": mid},
        {"type": "low", "count": low},
        {"type": "low", "count": low},
        {"type": "low", "count": low},
        {"type": "low", "count": low}
    ]

    high_density_centers = np.random.normal(loc=0.5, scale=0.1, size=(3, 2))
    medium_density_centers = np.random.normal(loc=0.5, scale=0.3, size=(3, 2))
    low_density_centers = np.random.uniform(low=0.0, high=1.0, size=(4, 2))

    region_centers = np.vstack([high_density_centers, medium_density_centers, low_density_centers])
    region_sizes = [0.1, 0.1, 0.1, 0.12, 0.12, 0.12, 0.25, 0.25, 0.25, 0.25]

    customer_points = []
    scale_region = 2

    for i, region in enumerate(regions):
        center_x, center_y = region_centers[i]
        size = region_sizes[i] * scale_region
        points = np.random.uniform(
            low=[center_x - size, center_y - size],
            high=[center_x + size, center_y + size],
            size=(region["count"], 2)
        )
        customer_points.append(points)

    customer_points = np.vstack(customer_points)

    kmeans = KMeans(n_clusters=warehouse_num, random_state=42, n_init=10)
    kmeans.fit(customer_points)
    warehouse_points = kmeans.cluster_centers_

    city_center = np.mean(region_centers, axis=0)
    distances = np.linalg.norm(low_density_centers - city_center, axis=1)
    farthest_index = np.argmax(distances)
    farthest_low_density_center = low_density_centers[farthest_index]
    distribution_centers = farthest_low_density_center + (np.random.rand(1, 2) - 0.5) * 0.2

    return customer_points, warehouse_points, distribution_centers


def calculate_distances(listA_coord, listB_coord):
    """
    计算 A 类点到 B 类点的欧氏距离矩阵
    返回 dist[i, j]
    """
    delta = listA_coord[:, np.newaxis, :] - listB_coord[np.newaxis, :, :]
    dist = np.sqrt(np.sum(delta ** 2, axis=2))
    return dist


def calculate_times(speed, dist1, dist2):
    """
    计算客户经前置仓再到郊区大仓的总时效

    dist1: 客户 -> 前置仓距离, shape=(客户数, 前置仓数)
    dist2: 前置仓 -> 郊区大仓距离, shape=(前置仓数, 1)
    """
    delivery_time = dist1 / speed['people_speed']
    veh_time = dist2 / speed['veh_speed']
    delivery_time += veh_time.T
    return delivery_time


def get_profit(dist1, delivery_time, cost, service, price, model, scaler):
    """
    利润函数：保持与你原始 MapMessage.py 一致

    注意：
    这里 dist1 实际上传入的是 w2d_dist（前置仓到郊区大仓距离）
    """
    mask_delivery_time = delivery_time.copy()
    for j in range(len(service)):
        if service[j] <= 0.5:
            mask_delivery_time[:, j] = 100

    customer_time = np.min(mask_delivery_time, axis=1)
    customer_warehouse = np.argmin(mask_delivery_time, axis=1)
    customer_price = price[customer_warehouse]

    time_feat = customer_time ** (1 / 2)
    price_feat = customer_price
    constprice_feat = np.full_like(time_feat, 75)

    data = np.column_stack((constprice_feat, time_feat, price_feat))
    columns = ["原价", "时效_开方", "选择的运费"]
    data_df = pd.DataFrame(data, columns=columns)

    feature_scaled = scaler.transform(data_df)
    data_scaled_const = sm.add_constant(feature_scaled, has_constant='add')
    y = model.predict(data_scaled_const)

    expected_revenue = np.sum(y * customer_price)

    fix_cost = np.sum(service)

    warehouse_load = np.zeros(len(service))
    for i, j in enumerate(customer_warehouse):
        warehouse_load[int(j)] += y[i]

    load_cost = 0.0
    for i in range(len(service)):
        load_cost += dist1[i, 0] * warehouse_load[i]

    target_v = expected_revenue - cost['c_fix'] * fix_cost - cost['c_veh'] * load_cost
    return target_v


# ============================================================
# 2. REHH 推理阶段动作采样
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
        return action, prob.detach().cpu().numpy()


# ============================================================
# 3. 决策关联分析：需求期望计算
# ============================================================

def compute_site_expected_demand(c2w_dist, w2d_dist, speed, price, loaded_model, load_scaler):
    """
    按你最终要求的口径计算“需求期望”：

    对每一个前置仓 j：
    - 不考虑它是否开启
    - 将其视为一个候选站点
    - 对所有客户 i 计算该客户在“选择前置仓 j 服务”下的 Logit 概率 p_ij
    - 将全部客户的 p_ij 加总，得到该前置仓的需求期望

    即：
        D_j = sum_i p_ij

    参数
    ----
    c2w_dist : ndarray, shape=(客户数, 前置仓数)
        客户到前置仓距离矩阵
    w2d_dist : ndarray, shape=(前置仓数, 1)
        前置仓到郊区大仓距离矩阵
    speed : dict
        {'veh_speed': ..., 'people_speed': ...}
    price : ndarray, shape=(前置仓数,)
        各前置仓配送价格
    loaded_model : statsmodels Logit 拟合结果
    load_scaler : sklearn scaler

    返回
    ----
    expected_demand : ndarray, shape=(前置仓数,)
        每个前置仓对全体客户的潜在吸引需求期望
    """
    price = np.asarray(price, dtype=float)
    customer_num, warehouse_num = c2w_dist.shape

    c2w_time = c2w_dist / speed["people_speed"]                   # (N, J)
    w2d_time = (w2d_dist[:, 0] / speed["veh_speed"])[None, :]     # (1, J)
    total_time = c2w_time + w2d_time                              # (N, J)

    expected_demand = np.zeros(warehouse_num, dtype=float)

    for j in range(warehouse_num):
        time_feat = np.sqrt(total_time[:, j])
        price_feat = np.full(customer_num, price[j], dtype=float)
        constprice_feat = np.full(customer_num, 75.0, dtype=float)

        data = np.column_stack((constprice_feat, time_feat, price_feat))
        columns = ["原价", "时效_开方", "选择的运费"]
        data_df = pd.DataFrame(data, columns=columns)

        feature_scaled = load_scaler.transform(data_df)
        data_scaled_const = sm.add_constant(feature_scaled, has_constant='add')
        y = loaded_model.predict(data_scaled_const)

        expected_demand[j] = float(np.sum(y))

    return expected_demand


def build_case_site_samples(case_id,
                            c2w_dist,
                            w2d_dist,
                            speed,
                            best_service,
                            best_price,
                            loaded_model,
                            load_scaler):
    """
    将单个算例的最优解拆解为逐前置仓样本
    """
    best_service = np.asarray(best_service, dtype=float)
    best_price = np.asarray(best_price, dtype=float)
    w2d_dist_vec = np.asarray(w2d_dist, dtype=float).reshape(-1)

    expected_demand = compute_site_expected_demand(
        c2w_dist=c2w_dist,
        w2d_dist=w2d_dist,
        speed=speed,
        price=best_price,
        loaded_model=loaded_model,
        load_scaler=load_scaler
    )

    rows = []
    warehouse_num = len(best_service)

    for j in range(warehouse_num):
        rows.append({
            "算例编号": int(case_id),
            "前置仓编号": int(j),
            "前置仓到郊区大仓距离": float(w2d_dist_vec[j]),
            "配送费用": float(best_price[j]),
            "需求期望": float(expected_demand[j]),
            "是否开启无人机配送服务": int(best_service[j] > 0.5)
        })

    return pd.DataFrame(rows)


# ============================================================
# 4. 单个算例运行 REHH 推理
# ============================================================

def run_hh(seed, ckpt_path, iteration):
    np.random.seed(seed)
    torch.manual_seed(seed)

    loaded_model = joblib.load("logit_model.joblib")
    load_scaler = joblib.load("logit_scaler.joblib")
    ckpt = torch.load(ckpt_path, map_location="cpu")

    warehouse_num = ckpt["warehouse_num"]
    scale_people = ckpt["scale_people"]
    pop_size = ckpt["pop_size"]
    B = ckpt["B"]
    n_elite = ckpt["n_elite"]
    Ts = ckpt["Ts"]
    step_cfg = ckpt["step_cfg"]
    op_mask = ckpt["op_mask"]

    speed = {'veh_speed': 1.0, 'people_speed': 0.4}
    cost = {'c_fix': 100, 'c_veh': 0.1}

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
    qnet = QNet(ckpt["state_dim"], action_dim=ckpt["action_dim"], hidden=128).to(device)
    qnet.load_state_dict(ckpt["qnet_state_dict"])
    qnet.eval()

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
    rng = np.random.default_rng(seed)

    def P_bad(t, tmax):
        return 0.20 - 0.19 * (t / max(tmax, 1))

    for it in range(iteration):
        elite_idx = np.argsort(-fitness_values)[:n_elite]
        elite_mean = compute_elite_mean(population, elite_idx)

        S_t = compute_state_vector(
            population, fitness_values,
            improve_hist, stagnation_len, last_action,
            op_reward_hist, op_success_hist, window=5
        )

        zfit, _, _ = safe_zscore(fitness_values)
        score = -zfit
        prob_bad = stable_softmax(score, T=Ts)
        batch_idx = weighted_sample_without_replacement(prob_bad, B)

        action, _ = sample_action_from_qnet(qnet, S_t, device, op_mask=op_mask, temperature=1.0)
        last_action = action

        mean_before = float(np.mean(fitness_values))
        best_before = float(np.max(fitness_values))
        gbest_ind = population[int(np.argmax(fitness_values))]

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

        mean_after = float(np.mean(fitness_values))
        R_raw = (mean_after - mean_before) / (abs(mean_before) + 1e-8)
        improve_hist.append(R_raw)
        best_after = float(np.max(fitness_values))
        stagnation_len = 0 if best_after > best_before else stagnation_len + 1

        success_flag = 1.0 if R_raw > 0 else 0.0
        op_reward_hist[action].append(float(np.clip(R_raw, -1, 1)))
        op_success_hist[action].append(success_flag)

        history_best.append(float(np.max(fitness_values)))

    best_idx = int(np.argmax(fitness_values))
    best_ind = population[best_idx]
    best_profit = float(fitness_values[best_idx])

    print(f"[Case {seed:02d}] Best fitness = {best_profit:.6f}")

    site_df = build_case_site_samples(
        case_id=seed,
        c2w_dist=c2w_dist,
        w2d_dist=w2d_dist,
        speed=speed,
        best_service=best_ind["service"],
        best_price=best_ind["price"],
        loaded_model=loaded_model,
        load_scaler=load_scaler
    )

    open_mask = np.asarray(best_ind["service"]) > 0.5
    open_num = int(np.sum(open_mask))
    avg_open_price = float(np.mean(np.asarray(best_ind["price"])[open_mask])) if open_num > 0 else 0.0

    summary_row = {
        "算例编号": int(seed),
        "最优利润": best_profit,
        "开启站点数": open_num,
        "已开启站点平均配送费用": avg_open_price,
        "运行时间(s)": float(time.perf_counter() - t0)
    }

    return history_best, summary_row, site_df


# ============================================================
# 5. 主函数：运行30个算例并导出结果
# ============================================================

def main():
    case_num = 30
    iteration = 2000
    ckpt_path = "saved_models/qnet-case200-iter2000-lr0.001.pt"

    history_best_total = np.zeros((case_num, iteration), dtype=np.float64)
    summary_rows = []
    all_site_df = []

    seeds = list(range(case_num))

    for idx, seed in enumerate(seeds):
        history_best, summary_row, site_df = run_hh(seed, ckpt_path, iteration)
        history_best_total[idx, :] = history_best
        summary_rows.append(summary_row)
        all_site_df.append(site_df)

    summary_df = pd.DataFrame(summary_rows)
    detail_df = pd.concat(all_site_df, axis=0, ignore_index=True)
    convergence_df = pd.DataFrame(
        np.mean(history_best_total, axis=0),
        columns=["profit_convergence"]
    )

    output_path = "实验结果/决策关联分析样本.xlsx"
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        detail_df.to_excel(writer, sheet_name="detail", index=False)
        convergence_df.to_excel(writer, sheet_name="convergence", index=False)

    print("\n===== 决策关联分析已完成 =====")
    print(f"样本总数: {len(detail_df)}")
    print(f"结果文件: {output_path}")
    print(f"平均运行时间(s): {summary_df['运行时间(s)'].mean():.4f}")

if __name__ == "__main__":
    main()