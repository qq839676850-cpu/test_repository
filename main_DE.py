# de_baseline.py
from MapMessage import case_generator, calculate_distances, calculate_times, get_profit
import numpy as np
import matplotlib.pyplot as plt
import joblib
import time
import pandas as pd


# =========================
# 工具函数
# =========================
def clip_vec(x, low, high):
    return np.clip(x, low, high)


def pack_ind(service, price):
    return {"service": service, "price": price}


def unpack_ind(ind):
    return ind["service"], ind["price"]


def initialize_population(pop_size, n, rng):
    pop = []
    for _ in range(pop_size):
        service = rng.uniform(0.0, 1.0, size=n)
        price = rng.uniform(0.5, 10.0, size=n)
        pop.append(pack_ind(service, price))
    return pop


def evaluate_population(pop, w2d_dist, c2d_time, cost, loaded_model, load_scaler):
    return np.array([
        get_profit(w2d_dist, c2d_time, cost, ind["service"], ind["price"], loaded_model, load_scaler)
        for ind in pop
    ], dtype=float)


def ensure_bounds(ind):
    ind["service"] = clip_vec(ind["service"], 0.0, 1.0)
    ind["price"] = clip_vec(ind["price"], 0.5, 10.0)
    return ind


# =========================
# DE 核心：rand/1/bin
# =========================
def de_mutation(pop, i, F, rng):
    """
    变异：v = x_r1 + F*(x_r2 - x_r3)
    这里对 service、price 各自做同样的操作
    """
    idxs = list(range(len(pop)))
    idxs.remove(i)
    r1, r2, r3 = rng.choice(idxs, size=3, replace=False)

    s1, p1 = unpack_ind(pop[r1])
    s2, p2 = unpack_ind(pop[r2])
    s3, p3 = unpack_ind(pop[r3])

    v_service = s1 + F * (s2 - s3)
    v_price = p1 + F * (p2 - p3)

    mutant = pack_ind(v_service, v_price)
    return ensure_bounds(mutant)


def de_crossover(target, mutant, Cr, rng):
    """
    binomial crossover：对每个维度以概率 Cr 取 mutant，否则取 target
    确保至少有一个维度来自 mutant（j_rand）
    """
    ts, tp = unpack_ind(target)
    ms, mp = unpack_ind(mutant)

    n = len(ts)
    j_rand = rng.integers(0, n)

    mask = rng.random(size=n) < Cr
    mask[j_rand] = True

    child_service = np.where(mask, ms, ts)

    # price 用独立 mask（也可复用同一个 mask；这里独立更灵活）
    mask_p = rng.random(size=n) < Cr
    mask_p[j_rand] = True
    child_price = np.where(mask_p, mp, tp)

    child = pack_ind(child_service, child_price)
    return ensure_bounds(child)


# =========================
# 主程序（与 HH 预算对齐）
# =========================
def run_de(seed, warehouse_num, pop_size, iters):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    scale_people = 2
    speed = {'veh_speed': 1, 'people_speed': 0.4}
    cost = {'c_fix': 100, 'c_veh': 0.02}

    loaded_model = joblib.load('logit_model.joblib')
    load_scaler = joblib.load('logit_scaler.joblib')

    # ---- DE 超参（经典范围）----
    F = 0.6      # 差分缩放（0.4~0.9 常见）
    Cr = 0.9     # 交叉概率（0.7~0.95 常见）

    # ---- 地图case（与你原代码一致）----
    customer_coord, warehouse_coord, distribution_coord = case_generator(scale_people, warehouse_num)
    c2w_dist = calculate_distances(customer_coord, warehouse_coord)
    w2d_dist = calculate_distances(warehouse_coord, distribution_coord)
    c2d_time = calculate_times(speed, c2w_dist, w2d_dist)

    t0 = time.perf_counter()

    # ---- 初始化 ----
    pop = initialize_population(pop_size, warehouse_num, rng)
    fit = evaluate_population(pop, w2d_dist, c2d_time, cost, loaded_model, load_scaler)

    history_best, history_mean = [], []

    # ---- DE 进化 ----
    for g in range(iters):
        best = float(np.max(fit))
        mean = float(np.mean(fit))
        history_best.append(best)
        history_mean.append(mean)

        new_pop = []
        new_fit = []

        for i in range(pop_size):
            target = pop[i]
            target_fit = float(fit[i])

            mutant = de_mutation(pop, i, F, rng)
            trial = de_crossover(target, mutant, Cr, rng)

            trial_fit = float(get_profit(w2d_dist, c2d_time, cost,
                                         trial["service"], trial["price"],
                                         loaded_model, load_scaler))

            # 选择：更好就替换（DE 的经典贪婪选择）
            if trial_fit >= target_fit:
                new_pop.append(trial)
                new_fit.append(trial_fit)
            else:
                new_pop.append(target)
                new_fit.append(target_fit)

        pop = new_pop
        fit = np.array(new_fit, dtype=float)

    # ---- 输出最优 ----
    best_idx = int(np.argmax(fit))
    best_ind = pop[best_idx]
    best_fit = float(fit[best_idx])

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
        gbest_fit, history_best, cpu_time = run_de(seed, warehouse_num, pop_size, iters)
        history_best_total[idx, :] = history_best
        history_times.append(cpu_time)

    df = pd.DataFrame(np.mean(history_best_total, 0), columns=["profit convergence"])
    df.to_excel("实验结果/de_convergence.xlsx", index=False)
    # ---- 收敛曲线 ----
    plt.figure(figsize=(10, 3))
    plt.plot(np.mean(history_best_total, 0), label="Best")
    plt.title("DE Convergence")
    plt.xlabel("Iteration")
    plt.ylabel("Fitness (Profit)")
    plt.grid(True)
    plt.legend()
    plt.show()

    print(np.mean(history_times))


if __name__ == "__main__":
    main()
