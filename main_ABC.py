# abc_baseline.py
from MapMessage import case_generator, calculate_distances, calculate_times, get_profit
import numpy as np
import matplotlib.pyplot as plt
import joblib


# =========================
# 1) 工具函数
# =========================
def clip_individual(ind, n):
    ind["service"] = np.clip(ind["service"], 0.0, 1.0)
    ind["price"] = np.clip(ind["price"], 0.5, 10.0)
    # 防御性：确保长度正确
    ind["service"] = ind["service"].reshape(n,)
    ind["price"] = ind["price"].reshape(n,)
    return ind


def initialize_population(pop_size, n, rng):
    pop = []
    for _ in range(pop_size):
        service = rng.uniform(0.0, 1.0, size=n)
        price = rng.uniform(0.5, 10.0, size=n)
        pop.append({"service": service, "price": price})
    return pop


def evaluate_population(pop, w2d_dist, c2d_time, cost, loaded_model, load_scaler):
    return np.array([
        get_profit(w2d_dist, c2d_time, cost, ind["service"], ind["price"], loaded_model, load_scaler)
        for ind in pop
    ], dtype=float)


def make_probs_from_fitness(fitness, eps=1e-12):
    """
    ABC 的 onlooker 选择通常使用概率：
        p_i ∝ fit_i
    但你的 fit 可能为负数，因此做平移到正数：
        s_i = fit_i - min(fit) + eps
        p_i = s_i / sum(s)
    """
    f = np.asarray(fitness, dtype=float)
    mn = float(np.min(f))
    s = f - mn + eps
    s_sum = float(np.sum(s))
    if s_sum <= 0:
        return np.ones_like(s) / len(s)
    return s / s_sum


def roulette_select(prob, rng):
    """
    轮盘赌选择一个索引
    """
    return int(rng.choice(np.arange(len(prob)), p=prob))


def neighbor_perturb(ind_i, ind_k, n, rng, phi_low=-1.0, phi_high=1.0):
    """
    ABC 邻域搜索（经典形式）：
        v_ij = x_ij + phi * (x_ij - x_kj)
    我们把所有变量拼成 2n 维，随机挑一个维度更新
    """
    x_s = ind_i["service"].copy()
    x_p = ind_i["price"].copy()

    k_s = ind_k["service"]
    k_p = ind_k["price"]

    # 在 2n 维里挑一个维度
    d = int(rng.integers(0, 2 * n))
    phi = float(rng.uniform(phi_low, phi_high))

    if d < n:
        j = d
        x_s[j] = x_s[j] + phi * (x_s[j] - k_s[j])
    else:
        j = d - n
        x_p[j] = x_p[j] + phi * (x_p[j] - k_p[j])

    cand = {"service": x_s, "price": x_p}
    return clip_individual(cand, n)


# =========================
# 2) ABC 主程序（与 HH 评估预算对齐）
# =========================
def main():
    # ---- 固定随机种子（与 HH 习惯一致）----
    seed = 42
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    # ---- 业务参数（与你原代码一致）----
    warehouse_num = 30
    scale_people = 2
    speed = {'veh_speed': 1, 'people_speed': 0.4}
    cost = {'c_fix': 100, 'c_veh': 0.02}

    loaded_model = joblib.load('logit_model.joblib')
    load_scaler = joblib.load('logit_scaler.joblib')

    # ---- 对齐 HH 评估预算 ----
    pop_size = 50
    hh_iteration = 2000
    hh_B_ratio = 0.2
    hh_B = max(1, int(hh_B_ratio * pop_size))
    total_eval_budget = hh_iteration * hh_B

    # ABC 每个 cycle 大约评估：employed pop_size + onlooker pop_size = 2*pop_size
    cycles = int(np.ceil(total_eval_budget / (2 * pop_size)))

    print(f"[Align] HH: pop={pop_size}, iters={hh_iteration}, B={hh_B} => eval≈{total_eval_budget}")
    print(f"[Align] ABC: pop={pop_size}, cycles={cycles} => eval≈{cycles*2*pop_size}")

    # ---- ABC 超参 ----
    # limit：一个食源连续多少次没改进就触发 scout 重置
    # 常用取值：limit = O(D * pop_size) 或者 O(D)
    D = 2 * warehouse_num
    limit = int(5 * D)  # 经验：维度越高，limit 给大些更稳

    # ---- 生成地图 case（与你原代码一致）----
    customer_coord, warehouse_coord, distribution_coord = case_generator(scale_people, warehouse_num)
    c2w_dist = calculate_distances(customer_coord, warehouse_coord)
    w2d_dist = calculate_distances(warehouse_coord, distribution_coord)
    c2d_time = calculate_times(speed, c2w_dist, w2d_dist)

    # ---- 初始化食源（=种群）----
    pop = initialize_population(pop_size, warehouse_num, rng)
    fit = evaluate_population(pop, w2d_dist, c2d_time, cost, loaded_model, load_scaler)

    # trials[i]：第 i 个食源连续未改进次数
    trials = np.zeros(pop_size, dtype=int)

    # 记录
    history_best, history_mean = [], []

    # 全局最优
    best_idx = int(np.argmax(fit))
    gbest_fit = float(fit[best_idx])
    gbest = {"service": pop[best_idx]["service"].copy(),
             "price": pop[best_idx]["price"].copy()}

    # =========================
    # ABC cycles
    # =========================
    for c in range(cycles):

        # 记录
        cur_best = float(np.max(fit))
        cur_mean = float(np.mean(fit))
        history_best.append(cur_best)
        history_mean.append(cur_mean)

        # -------- (1) Employed Bees Phase --------
        for i in range(pop_size):
            # 选一个 k != i
            k = int(rng.integers(0, pop_size - 1))
            if k >= i:
                k += 1

            cand = neighbor_perturb(pop[i], pop[k], warehouse_num, rng)
            cand_fit = float(get_profit(w2d_dist, c2d_time, cost,
                                        cand["service"], cand["price"],
                                        loaded_model, load_scaler))

            if cand_fit >= float(fit[i]):  # 贪婪接受（最大化）
                pop[i] = cand
                fit[i] = cand_fit
                trials[i] = 0
            else:
                trials[i] += 1

        # -------- (2) Onlooker Bees Phase --------
        prob = make_probs_from_fitness(fit)
        # 通常 onlooker 数量 = employed 数量 = pop_size
        for _ in range(pop_size):
            i = roulette_select(prob, rng)

            k = int(rng.integers(0, pop_size - 1))
            if k >= i:
                k += 1

            cand = neighbor_perturb(pop[i], pop[k], warehouse_num, rng)
            cand_fit = float(get_profit(w2d_dist, c2d_time, cost,
                                        cand["service"], cand["price"],
                                        loaded_model, load_scaler))

            if cand_fit >= float(fit[i]):
                pop[i] = cand
                fit[i] = cand_fit
                trials[i] = 0
            else:
                trials[i] += 1

        # -------- (3) Scout Bees Phase --------
        # 连续 limit 次未改进 -> 随机重置该食源
        for i in range(pop_size):
            if trials[i] >= limit:
                pop[i] = {"service": rng.uniform(0.0, 1.0, size=warehouse_num),
                          "price": rng.uniform(0.5, 10.0, size=warehouse_num)}
                pop[i] = clip_individual(pop[i], warehouse_num)
                fit[i] = float(get_profit(w2d_dist, c2d_time, cost,
                                          pop[i]["service"], pop[i]["price"],
                                          loaded_model, load_scaler))
                trials[i] = 0

        # 更新全局最优
        bi = int(np.argmax(fit))
        if float(fit[bi]) > gbest_fit:
            gbest_fit = float(fit[bi])
            gbest["service"] = pop[bi]["service"].copy()
            gbest["price"] = pop[bi]["price"].copy()

        if (c + 1) % 20 == 0:
            print(f"[ABC] Cycle {c+1}/{cycles} | best={gbest_fit:.6f} | mean={cur_mean:.6f} | limit={limit}")

    # =========================
    # 输出与可视化
    # =========================
    print("\n[ABC] Finished")
    print(f"Best Fitness = {gbest_fit:.6f}")
    print("Service:", gbest["service"])
    print("Price:", gbest["price"])

    # 地图可视化（与你之前一致）
    plt.figure(figsize=(8, 8))
    plt.scatter(customer_coord[:, 0], customer_coord[:, 1], c='lightblue', s=10, label="客户点")
    plt.scatter(warehouse_coord[:, 0], warehouse_coord[:, 1], c='red', marker='s', s=10, label="前置仓")
    plt.scatter(distribution_coord[:, 0], distribution_coord[:, 1], c='black', marker='X', s=150, label="配送中心")

    open_idx = np.where(gbest["service"] > 0.5)[0]
    plt.scatter(warehouse_coord[open_idx, 0], warehouse_coord[open_idx, 1],
                c='green', marker='o', s=50, label="开放前置仓")

    for idx in open_idx:
        x, y = warehouse_coord[idx, 0], warehouse_coord[idx, 1]
        price = gbest["price"][idx]
        plt.text(x, y, f"{price:.2f}", fontsize=9, color='green',
                 ha='center', va='bottom', weight='bold')

    plt.legend()
    plt.title("ABC Baseline：城市客户点、前置仓和配送中心分布\n(绿色为开放前置仓及价格)")
    plt.show()

    # 收敛曲线
    plt.figure(figsize=(10, 3))
    plt.plot(history_best, label="Best")
    plt.plot(history_mean, label="Mean")
    plt.title("ABC Convergence (Budget-aligned with HH)")
    plt.xlabel("Cycle")
    plt.ylabel("Fitness (Profit)")
    plt.grid(True)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
