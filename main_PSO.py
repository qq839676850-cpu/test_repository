
from MapMessage import case_generator, calculate_distances, calculate_times, get_profit
import numpy as np
import matplotlib.pyplot as plt
import joblib
import time
import pandas as pd


# =========================
# 1) 工具函数
# =========================
def clip_individual(ind, service_low=0.0, service_high=1.0, price_low=0.5, price_high=10.0):
    ind["service"] = np.clip(ind["service"], service_low, service_high)
    ind["price"] = np.clip(ind["price"], price_low, price_high)
    return ind


def initialize_swarm(pop_size, n, rng):
    """
    初始化粒子位置+速度
    位置：连续编码 service(0~1), price(0.5~10)
    速度：初始化为较小随机值
    """
    swarm = []
    for _ in range(pop_size):
        service = rng.uniform(0.0, 1.0, size=n)
        price = rng.uniform(0.5, 10.0, size=n)

        # 速度范围给一个相对温和的初值（可调）
        v_service = rng.uniform(-0.1, 0.1, size=n)
        v_price = rng.uniform(-1.0, 1.0, size=n)

        swarm.append({
            "service": service, "price": price,
            "v_service": v_service, "v_price": v_price
        })
    return swarm


def evaluate_swarm(swarm, w2d_dist, c2d_time, cost, loaded_model, load_scaler):
    fitness = np.array([
        get_profit(w2d_dist, c2d_time, cost,
                   p["service"], p["price"],
                   loaded_model, load_scaler)
        for p in swarm
    ], dtype=float)
    return fitness


# =========================
# 2) PSO 主程序（与HH评估预算对齐）
# =========================
def run_pso(seed, warehouse_num, pop_size, iters):
    # ---- 复现种子 ---
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    # ---- 业务参数 ----
    scale_people = 2
    speed = {'veh_speed': 1, 'people_speed': 0.4}
    cost = {'c_fix': 100, 'c_veh': 0.02}
    loaded_model = joblib.load('logit_model.joblib')
    load_scaler = joblib.load('logit_scaler.joblib')

    # ---- PSO 超参（经典PSO）----
    # 惯性权重 w：可以线性衰减（常用提升收敛）
    w_max, w_min = 0.9, 0.4
    c1 = 1.5   # 个体学习因子
    c2 = 1.5   # 群体学习因子

    # 速度裁剪（防止爆炸）
    v_service_max = 0.2
    v_price_max = 2.0

    # ---- 生成地图case（与你原代码一致）----
    customer_coord, warehouse_coord, distribution_coord = case_generator(scale_people, warehouse_num)
    c2w_dist = calculate_distances(customer_coord, warehouse_coord)
    w2d_dist = calculate_distances(warehouse_coord, distribution_coord)
    c2d_time = calculate_times(speed, c2w_dist, w2d_dist)

    t0 = time.perf_counter()

    # ---- 初始化粒子群 ----
    swarm = initialize_swarm(pop_size, warehouse_num, rng)
    fitness = evaluate_swarm(swarm, w2d_dist, c2d_time, cost, loaded_model, load_scaler)

    # 个体最优 pbest
    pbest_pos = [{"service": p["service"].copy(), "price": p["price"].copy()} for p in swarm]
    pbest_fit = fitness.copy()

    # 全局最优 gbest
    gbest_idx = int(np.argmax(fitness))
    gbest_pos = {"service": swarm[gbest_idx]["service"].copy(),
                 "price": swarm[gbest_idx]["price"].copy()}
    gbest_fit = float(fitness[gbest_idx])

    history_best = []

    # ---- PSO 迭代 ----
    for t in range(iters):
        # 惯性权重线性衰减
        w = w_max - (w_max - w_min) * (t / max(iters - 1, 1))

        mean_fit = float(np.mean(fitness))
        history_best.append(gbest_fit)

        # 更新每个粒子
        for i in range(pop_size):
            p = swarm[i]

            r1 = rng.random(size=warehouse_num)
            r2 = rng.random(size=warehouse_num)

            # --- service 更新 ---
            v_s = (w * p["v_service"]
                   + c1 * r1 * (pbest_pos[i]["service"] - p["service"])
                   + c2 * r2 * (gbest_pos["service"] - p["service"]))
            v_s = np.clip(v_s, -v_service_max, v_service_max)
            x_s = p["service"] + v_s

            # --- price 更新 ---
            r1p = rng.random(size=warehouse_num)
            r2p = rng.random(size=warehouse_num)
            v_p = (w * p["v_price"]
                   + c1 * r1p * (pbest_pos[i]["price"] - p["price"])
                   + c2 * r2p * (gbest_pos["price"] - p["price"]))
            v_p = np.clip(v_p, -v_price_max, v_price_max)
            x_p = p["price"] + v_p

            # clip回合法范围
            p["service"] = np.clip(x_s, 0.0, 1.0)
            p["price"] = np.clip(x_p, 0.5, 10.0)
            p["v_service"] = v_s
            p["v_price"] = v_p

        # 评估新群体
        fitness = evaluate_swarm(swarm, w2d_dist, c2d_time, cost, loaded_model, load_scaler)

        # 更新 pbest / gbest
        improved = fitness > pbest_fit
        for i in np.where(improved)[0]:
            pbest_fit[i] = float(fitness[i])
            pbest_pos[i]["service"] = swarm[i]["service"].copy()
            pbest_pos[i]["price"] = swarm[i]["price"].copy()

        cur_best_idx = int(np.argmax(fitness))
        cur_best_fit = float(fitness[cur_best_idx])
        if cur_best_fit > gbest_fit:
            gbest_fit = cur_best_fit
            gbest_pos["service"] = swarm[cur_best_idx]["service"].copy()
            gbest_pos["price"] = swarm[cur_best_idx]["price"].copy()

    return gbest_fit, history_best, time.perf_counter() - t0


def main():
    case_num = 10
    seeds = list(range(0, case_num))
    warehouse_num = 30
    pop_size = 50
    hh_iteration = 2000
    hh_B_ratio = 0.2
    hh_B = max(1, int(hh_B_ratio * pop_size))
    total_eval_budget = hh_iteration * hh_B
    # PSO 每轮评估 pop_size 次 => iters = ceil(budget/pop_size)
    iters = int(np.ceil(total_eval_budget / pop_size))

    history_best_total = np.zeros((case_num, iters), dtype=np.float64)
    history_times = []

    for idx, seed in enumerate(seeds):
        gbest_fit, history_best, cpu_time = run_pso(seed, warehouse_num, pop_size, iters)
        history_best_total[idx, :] = history_best
        history_times.append(cpu_time)

    df = pd.DataFrame(np.mean(history_best_total, 0), columns=["profit convergence"])
    df.to_excel("实验结果/pso_convergence.xlsx", index=False)
    # ---- 收敛曲线 ----
    plt.figure(figsize=(10, 3))
    plt.plot(np.mean(history_best_total, 0), label="Best")
    plt.title("PSO Convergence")
    plt.xlabel("Iteration")
    plt.ylabel("Fitness (Profit)")
    plt.grid(True)
    plt.legend()
    plt.show()

    print(np.mean(history_times))

if __name__ == "__main__":
    main()
