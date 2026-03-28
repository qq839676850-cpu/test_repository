# ga_baseline.py
from MapMessage import case_generator, calculate_distances, calculate_times, get_profit
import numpy as np
import matplotlib.pyplot as plt
import joblib
import time
import pandas as pd


# =========================
# 1) GA 工具函数
# =========================
def clip_individual(ind, service_low=0.0, service_high=1.0, price_low=0.5, price_high=10.0):
    ind["service"] = np.clip(ind["service"], service_low, service_high)
    ind["price"] = np.clip(ind["price"], price_low, price_high)
    return ind


def initialize_population(pop_size, n, rng):
    population = []
    for _ in range(pop_size):
        service = rng.uniform(0.0, 1.0, size=n)
        price = rng.uniform(0.5, 10.0, size=n)
        population.append({"service": service, "price": price})
    return population


def evaluate_population(population, w2d_dist, c2d_time, cost, loaded_model, load_scaler):
    fitness = np.array([
        get_profit(w2d_dist, c2d_time, cost,
                   ind["service"], ind["price"],
                   loaded_model, load_scaler)
        for ind in population
    ], dtype=float)
    return fitness


def tournament_select(population, fitness, k, rng):
    idxs = rng.integers(0, len(population), size=k)
    best = idxs[np.argmax(fitness[idxs])]
    return {"service": population[best]["service"].copy(),
            "price": population[best]["price"].copy()}


def sbx_crossover(p1, p2, eta_c, rng):
    x1, y1 = p1["service"].copy(), p1["price"].copy()
    x2, y2 = p2["service"].copy(), p2["price"].copy()

    u = rng.random(size=x1.shape)
    beta = np.where(u <= 0.5, (2*u) ** (1.0/(eta_c+1.0)),
                    (1.0/(2*(1-u))) ** (1.0/(eta_c+1.0)))
    c1_service = 0.5 * ((1+beta)*x1 + (1-beta)*x2)
    c2_service = 0.5 * ((1-beta)*x1 + (1+beta)*x2)

    u = rng.random(size=y1.shape)
    beta = np.where(u <= 0.5, (2*u) ** (1.0/(eta_c+1.0)),
                    (1.0/(2*(1-u))) ** (1.0/(eta_c+1.0)))
    c1_price = 0.5 * ((1+beta)*y1 + (1-beta)*y2)
    c2_price = 0.5 * ((1-beta)*y1 + (1+beta)*y2)

    c1 = clip_individual({"service": c1_service, "price": c1_price})
    c2 = clip_individual({"service": c2_service, "price": c2_price})
    return c1, c2


def polynomial_mutation(ind, p_mut, eta_m, rng):
    x = ind["service"].copy()
    y = ind["price"].copy()

    # service in [0,1]
    mask = rng.random(size=x.shape) < p_mut
    if np.any(mask):
        u = rng.random(size=x.shape)
        delta = np.where(u < 0.5,
                         (2*u) ** (1.0/(eta_m+1.0)) - 1.0,
                         1.0 - (2*(1-u)) ** (1.0/(eta_m+1.0)))
        x = x + mask.astype(float) * delta * 0.15  # 可调

    # price in [0.5,10]
    mask = rng.random(size=y.shape) < p_mut
    if np.any(mask):
        u = rng.random(size=y.shape)
        delta = np.where(u < 0.5,
                         (2*u) ** (1.0/(eta_m+1.0)) - 1.0,
                         1.0 - (2*(1-u)) ** (1.0/(eta_m+1.0)))
        y = y + mask.astype(float) * delta * 1.5   # 可调

    return clip_individual({"service": x, "price": y})


# =========================
# 2) 主程序（与HH参数对齐）
# =========================
def run_ga(seed, warehouse_num, pop_size, iters):
    # ---- 复现种子（你HH用的np.random.seed(42)）----
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    # ---- 你的原始业务参数 ----
    scale_people = 2
    speed = {'veh_speed': 1, 'people_speed': 0.4}
    cost = {'c_fix': 100, 'c_veh': 0.02}
    loaded_model = joblib.load('logit_model.joblib')
    load_scaler = joblib.load('logit_scaler.joblib')

    # ---- GA超参（其余不变）----
    elite_num = max(2, int(0.1 * pop_size))      # 精英10%
    tourn_k = 3
    pc = 0.9
    p_mut = 1.0 / (2 * warehouse_num)            # 每维变异概率
    eta_c = 15
    eta_m = 20

    # ---- 生成地图case（与你原代码一致）----
    customer_coord, warehouse_coord, distribution_coord = case_generator(scale_people, warehouse_num)
    c2w_dist = calculate_distances(customer_coord, warehouse_coord)
    w2d_dist = calculate_distances(warehouse_coord, distribution_coord)
    c2d_time = calculate_times(speed, c2w_dist, w2d_dist)

    t0 = time.perf_counter()

    # ---- 初始化 ----
    population = initialize_population(pop_size, warehouse_num, rng)
    fitness = evaluate_population(population, w2d_dist, c2d_time, cost, loaded_model, load_scaler)

    history_best, history_mean = [], []

    # ---- GA进化 ----
    for g in range(iters):
        idx_sort = np.argsort(-fitness)
        elites = [population[i] for i in idx_sort[:elite_num]]

        best_fit = float(fitness[idx_sort[0]])
        mean_fit = float(np.mean(fitness))
        history_best.append(best_fit)
        history_mean.append(mean_fit)

        new_population = []
        for e in elites:
            new_population.append({"service": e["service"].copy(), "price": e["price"].copy()})

        while len(new_population) < pop_size:
            p1 = tournament_select(population, fitness, tourn_k, rng)
            p2 = tournament_select(population, fitness, tourn_k, rng)

            if rng.random() < pc:
                c1, c2 = sbx_crossover(p1, p2, eta_c, rng)
            else:
                c1 = {"service": p1["service"].copy(), "price": p1["price"].copy()}
                c2 = {"service": p2["service"].copy(), "price": p2["price"].copy()}

            c1 = polynomial_mutation(c1, p_mut, eta_m, rng)
            c2 = polynomial_mutation(c2, p_mut, eta_m, rng)

            new_population.append(c1)
            if len(new_population) < pop_size:
                new_population.append(c2)

        population = new_population
        fitness = evaluate_population(population, w2d_dist, c2d_time, cost, loaded_model, load_scaler)

    # ---- 输出最优 ----
    best_idx = int(np.argmax(fitness))
    best_ind = population[best_idx]
    best_fit = float(fitness[best_idx])

    return best_fit, history_best, time.perf_counter() - t0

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
        gbest_fit, history_best, cpu_time = run_ga(seed, warehouse_num, pop_size, iters)
        history_best_total[idx, :] = history_best
        history_times.append(cpu_time)

    df = pd.DataFrame(np.mean(history_best_total, 0), columns=["profit convergence"])
    df.to_excel("实验结果/ga_convergence.xlsx", index=False)
    # ---- 收敛曲线 ----
    plt.figure(figsize=(10, 3))
    plt.plot(np.mean(history_best_total, 0), label="Best")
    plt.title("GA Convergence")
    plt.xlabel("Iteration")
    plt.ylabel("Fitness (Profit)")
    plt.grid(True)
    plt.legend()
    plt.show()

    print(np.mean(history_times))

if __name__ == "__main__":
    main()

