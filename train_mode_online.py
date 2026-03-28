
"""
本文件是在线学习的版本，论文版是使用离线学习版本
"""
from MapMessage import case_generator, calculate_distances, calculate_times, get_profit
import numpy as np
import matplotlib.pyplot as plt
import joblib

import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
from hh_dqn_utils import (
    initialize_population, safe_zscore, stable_softmax, weighted_sample_without_replacement,
    compute_state_vector, compute_elite_mean, apply_operator,
    QNet, ReplayBuffer, huber_loss
)

# 比比拉布八八伯一
# -----------------------------
# 5) 主程序（你的参数与地图部分保持不变）
# -----------------------------
np.random.seed(42)
warehouse_num = 30
scale_people = 2
people_speed = 0.4
speed = {'veh_speed': 1, 'people_speed': 0.4}
cost = {'c_fix': 100, 'c_veh': 0.02}
loaded_model = joblib.load('logit_model.joblib')
load_scaler = joblib.load('logit_scaler.joblib')

pop_size = 50
iteration = 1000   # 迭代次数

customer_coord, warehouse_coord, distribution_coord = case_generator(scale_people, warehouse_num)
c2w_dist = calculate_distances(customer_coord, warehouse_coord)
w2d_dist = calculate_distances(warehouse_coord, distribution_coord)
c2d_time = calculate_times(speed, c2w_dist, w2d_dist)

history_best_fitness = []
history_best_individual = []

# 初始种群与适应度
population = initialize_population(pop_size, warehouse_num)
fitness_values = np.array([
    get_profit(w2d_dist, c2d_time, cost, ind["service"], ind["price"], loaded_model, load_scaler)
    for ind in population
], dtype=float)

# -----------------------------
# 6) DQN + HH 参数（你可以按论文需要微调）
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 线性衰减随机选算子概率：rho_t
rho0, rho_min = 0.5, 0.1  # 初始随机概率、最小随机概率（线性衰减）
# 子群大小与精英数量
B = max(5, int(0.5 * pop_size))   # 每次更新50%的个体
n_elite = max(3, int(0.2 * pop_size))  # 精英20%

# softmax抽样温度
Ts = 1.0
# SA接受“坏解”概率：0.2 -> 0.01（线性）
def P_bad(t, tmax):
    return 0.20 - 0.19 * (t / max(tmax, 1))


# 7个算子步长配置（可调）
step_cfg = dict(
    alpha=0.1,  # 靠近强度
    beta=0.05,  # 全局结构破坏强度
    F=0.3,      # 差分强度
    sigma_x=0.08,   # service噪声
    sigma_y=0.5,    # price噪声
    p_cross=0.2,  # service均匀交叉概率
    lam_low=0.0, lam_high=0.2,  # price算术交叉 blend 范围
    mut_rate=0.05,  # mutation维度比例
    price_mut_sigma=0.2,  # price mutation强度
    k_price=3,  # 随机挑选k个（有开启的）仓库的价格进行微调
    price_step_low=0.02,    # 微调的价格下限
    price_step_high=0.2     # 微调的价格上限
)

# DQN超参
gamma = 0.90
lr = 0.005  # 已确定
batch_size = 32
buffer_capacity = 512
warmup = 200
target_sync = 50   # 每n次迭代/更新把主网络参数复制给目标网络一次
grad_clip = 5.0
improve_hist_len = 10        # 算子历史记录的长度
reward_window_len = 100     # 奖励历史记录的长度
op_mask = []  # 屏蔽指定算子

# ---------- 记录 DQN softmax 概率曲线 ----------
prob_history = np.zeros((iteration, 6), dtype=np.float32)   # 每轮6个算子的概率
rand_flag_history = np.zeros(iteration, dtype=np.int32)     # 1表示本轮走了随机动作，0表示走DQN
# ----------------------------------------------------

# 算子记忆（近5次）
mem_window = 5
op_reward_hist = [deque(maxlen=mem_window) for _ in range(6)]
op_success_hist = [deque(maxlen=mem_window) for _ in range(6)]

# 进展历史
improve_hist = deque(maxlen=improve_hist_len)
reward_window = deque(maxlen=reward_window_len)
reward_window.append(0)
stagnation_len = 0
last_action = None

# 个体记忆：pbest 与 last_delta
pbest_ind = [{"service": ind["service"].copy(), "price": ind["price"].copy()} for ind in population]
pbest_fit = fitness_values.copy()
last_delta = [{"service": np.zeros(warehouse_num), "price": np.zeros(warehouse_num)} for _ in range(pop_size)]

# 初始化状态维度（先构造一次）
tmp_state = compute_state_vector(population, fitness_values, improve_hist, stagnation_len, last_action,
                                 op_reward_hist, op_success_hist, window=5)
state_dim = tmp_state.shape[0]

qnet = QNet(state_dim, action_dim=6, hidden=128).to(device)
qtar = QNet(state_dim, action_dim=6, hidden=128).to(device)
qtar.load_state_dict(qnet.state_dict())
optim_q = optim.Adam(qnet.parameters(), lr=lr)
replay = ReplayBuffer(capacity=buffer_capacity)

rng = np.random.default_rng()

# -----------------------------
# 7) 核心迭代部分：DQN选算子 + 更新种群 + 训练DQN
# -----------------------------
for it in range(iteration):

    # 计算本轮随机选算子概率（线性衰减）
    #rho_t = max(rho_min, rho0 - (rho0 - rho_min) * (it / max(iteration, 1)))
    rho_t = 0
    # 1) 精英集
    elite_idx = np.argsort(-fitness_values)[:n_elite]  # 降序取前n_elite
    elite_mean = compute_elite_mean(population, elite_idx)

    # 2) 构造状态 S_t
    S_t = compute_state_vector(population, fitness_values,
                               improve_hist, stagnation_len, last_action,
                               op_reward_hist, op_success_hist, window=5)

    # 3) 按softmax(越差越易抽中)抽取需要更新的子群 B_t
    zfit, muF, stdF = safe_zscore(fitness_values)          # 均值0/方差1
    score = -zfit                                          # 越差越大
    prob = stable_softmax(score, T=Ts)
    batch_idx = weighted_sample_without_replacement(prob, B)

    # 4) 选算子：以rho_t随机，否则用DQN贪婪
    if rng.random() < rho_t:
        action = int(rng.integers(0, 6))
        rand_flag_history[it] = 1
    else:
        rand_flag_history[it] = 0   # 用于记录本轮的算子是否为随机选择
        with torch.no_grad():
            qs = qnet(torch.tensor(S_t, device=device).unsqueeze(0)).squeeze(0)

            mask = torch.ones_like(qs, dtype=torch.bool)
            qs[op_mask] = -100000
            prob = torch.softmax(qs, dim=0)
            prob_history[it, :] = prob
            action = int(torch.multinomial(prob, num_samples=1).item())  # 按概率抽一个动作

    # 5) 对子群应用算子 + SA接受
    mean_before = float(np.mean(fitness_values))
    best_before = float(np.max(fitness_values))
    gbest_ind = population[int(np.argmax(fitness_values))]

    # 统计本轮“成功”（用于算子记忆）：这里定义为 mean fitness 是否提升
    accepted_cnt = 0

    for idx in batch_idx:
        idx = int(idx)
        parent = population[idx]
        parent_fit = float(fitness_values[idx])

        cand, delta = apply_operator(action, idx, population, fitness_values,
                                     gbest_ind, elite_mean, pbest_ind, last_delta,
                                     step_cfg, rng)

        # 评估候选适应度（利润）
        cand_fit = float(get_profit(w2d_dist, c2d_time, cost,
                                    cand["service"], cand["price"],
                                    loaded_model, load_scaler))

        # SA接受（你定义的简化版：坏解以 P_bad 接受）
        if cand_fit >= parent_fit:
            accept = True
        else:
            accept = (rng.random() < P_bad(it, iteration))

        if accept:
            population[idx] = cand
            fitness_values[idx] = cand_fit
            last_delta[idx] = delta
            accepted_cnt += 1

            # 更新个体pbest
            if cand_fit > pbest_fit[idx]:
                pbest_fit[idx] = cand_fit
                pbest_ind[idx] = {"service": cand["service"].copy(), "price": cand["price"].copy()}
        else:
            # 不接受则可轻微衰减历史方向，避免一直用旧方向抖动
            last_delta[idx]["service"].fill(0.0)
            last_delta[idx]["price"].fill(0.0)

    # 6) 计算奖励：均值提升比例 + clip
    mean_after = float(np.mean(fitness_values))
    best_after = float(np.max(fitness_values))

    R_raw_1 = (best_after - best_before) / (abs(best_before) + 1e-8)      # 用最优值提升幅度作为奖励
    R_raw_2 = (mean_after - mean_before) / (abs(mean_before) + 1e-8)    # 用平均值提升幅度作为奖励
    R_raw = 0.97 * R_raw_1 + 0.03 * R_raw_2
    reward_window.append(R_raw)
    std_r = float(np.std(reward_window)) + 1e-8
    # 自适应放大：后期std变小 => R_scaled变大
    R_scaled = 1 * R_raw / std_r

    R = float(np.clip(R_scaled, -1, 1))

    # 进展历史与停滞长度更新（停滞：best未提升）
    improve_hist.append(R_raw)
    if best_after > best_before:
        stagnation_len = 0
    else:
        stagnation_len += 1

    # 算子记忆更新（近5次的收益（即奖励/均值提升比例）/成功率）
    success_flag = 1.0 if R_raw > 0 else 0.0
    op_reward_hist[action].append(R)
    op_success_hist[action].append(success_flag)

    # 7) 得到下一状态 S_{t+1}，写入回放
    last_action = action
    S_t1 = compute_state_vector(population, fitness_values,
                                improve_hist, stagnation_len, last_action,
                                op_reward_hist, op_success_hist, window=5)

    done = (it == iteration - 1)
    replay.push(S_t, action, R, S_t1, done)

    # 8) DQN训练（Double DQN + Huber + target network）
    if len(replay) >= max(warmup, batch_size):
        s, a, r, s2, d = replay.sample(batch_size=batch_size)

        s = torch.tensor(s, device=device)
        a = torch.tensor(a, device=device, dtype=torch.long).unsqueeze(1)
        r = torch.tensor(r, device=device).unsqueeze(1)
        s2 = torch.tensor(s2, device=device)
        d = torch.tensor(d, device=device).unsqueeze(1)

        # 当前Q
        q_sa = qnet(s).gather(1, a)

        # Double DQN target
        with torch.no_grad():
            a2 = torch.argmax(qnet(s2), dim=1, keepdim=True)
            q_target = qtar(s2).gather(1, a2)
            y = r + gamma * (1.0 - d) * q_target

        td = q_sa - y   # TD误差计算
        loss = huber_loss(td, delta=1.0).mean()

        optim_q.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(qnet.parameters(), grad_clip)
        optim_q.step()

        # 同步目标网络
        if (it % target_sync) == 0:
            qtar.load_state_dict(qnet.state_dict())

    # 9) 记录并输出当前最优
    cur_best_fitness = float(np.max(fitness_values))
    if it % 50 == 0:
        print(f"Generation {it}: Best Fitness = {cur_best_fitness:.6f} | mean={mean_after:.6f} | R={R:.4f} | rho={rho_t:.3f} | op={action}")

    cur_best_individual = population[int(np.argmax(fitness_values))]
    history_best_fitness.append(cur_best_fitness)
    history_best_individual.append({"service": cur_best_individual["service"].copy(),
                                    "price": cur_best_individual["price"].copy()})

# -----------------------------
# 8) 输出最优解（你的后处理部分保持不变）
# -----------------------------
print(f"最优解:{max(history_best_fitness)}")
best_individual = history_best_individual[int(np.argmax(history_best_fitness))]
print("Service:", best_individual["service"])
print("Price:", best_individual["price"])

# plt.figure(figsize=(8, 8))
# plt.scatter(customer_coord[:, 0], customer_coord[:, 1], c='lightblue', s=10, label="客户点")
# plt.scatter(warehouse_coord[:, 0], warehouse_coord[:, 1], c='red', marker='s', s=10, label="前置仓")
# plt.scatter(distribution_coord[:, 0], distribution_coord[:, 1], c='black', marker='X', s=150, label="配送中心")
#
# # 注意：service 是连续编码，这里按阈值解码得到开放站点
# open_idx = np.where(best_individual["service"] > 0.5)[0]
# plt.scatter(warehouse_coord[open_idx, 0], warehouse_coord[open_idx, 1],
#             c='green', marker='o', s=50, label="开放前置仓")
#
# for idx in open_idx:
#     x, y = warehouse_coord[idx, 0], warehouse_coord[idx, 1]
#     price = best_individual["price"][idx]
#     plt.text(x, y, f"{price:.2f}", fontsize=9, color='green',
#              ha='center', va='bottom', weight='bold')

# plt.legend()
# plt.title("城市客户点、前置仓和配送中心的分布\n(绿色标注为开放前置仓及对应配送价格)")
# plt.show()
#
# plt.figure(figsize=(10, 3))
# plt.plot(history_best_fitness, marker='o')
# plt.title('History of Best Fitness')
# plt.xlabel('Generation')
# plt.ylabel('Best Fitness')
# plt.grid(True)
# plt.show()
#
# # -----------------------------
# # DQN softmax 动作概率曲线（7条）
# # -----------------------------
# plt.figure(figsize=(12, 4))
# x = np.arange(iteration)
#
# for a in range(6):
#     plt.plot(x, prob_history[:, a], label=f"Op{a}")
#
# plt.title("DQN Softmax Action Probability Over Iterations")
# plt.xlabel("Iteration")
# plt.ylabel("Probability (softmax)")
# plt.grid(True)
# plt.legend(ncol=6, fontsize=9)
# plt.show()

import matplotlib as mpl
import matplotlib.pyplot as plt

# 字体：中文优先宋体/微软雅黑兜底，英文用 Times
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei', 'Arial Unicode MS']
mpl.rcParams['font.serif'] = ['Times New Roman']

plt.figure(figsize=(7.2, 7.2), dpi=200)

plt.scatter(customer_coord[:,0], customer_coord[:,1],
            s=14, facecolors='none', edgecolors='0.50', linewidths=0.6,
            alpha=0.85, label="客户点", zorder=1)

plt.scatter(warehouse_coord[:,0], warehouse_coord[:,1],
            s=55, marker='s', facecolors='white', edgecolors='0.10', linewidths=1.1,
            label="前置仓", zorder=3)

plt.scatter(distribution_coord[:,0], distribution_coord[:,1],
            s=180, marker='X', c='0.10', edgecolors='0.10', linewidths=1.3,
            label="郊区大仓", zorder=4)

ax = plt.gca()
for lab in ax.get_xticklabels() + ax.get_yticklabels():
    lab.set_fontname("Times New Roman")
ax.set_aspect('equal', adjustable='box')
ax.grid(True, linestyle='--', linewidth=0.6, color='0.88')
for sp in ax.spines.values():
    sp.set_color('0.25')

plt.xlabel("x", fontname="Times New Roman", fontsize=12)
plt.ylabel("y", fontname="Times New Roman", fontsize=12)

plt.legend(
    loc='lower left',
    bbox_to_anchor=(0.02, 0.02),
    borderaxespad=0.0,
    frameon=True, framealpha=1, edgecolor='0.25',
    prop={'family': 'SimSun'}   # 图例中文强制宋体
)

plt.tight_layout()
plt.savefig("case_bw.svg", bbox_inches="tight", pad_inches=0.02)
plt.show()
