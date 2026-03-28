# hh_dqn_utils.py
from MapMessage import case_generator, calculate_distances, calculate_times, get_profit
import numpy as np
import matplotlib.pyplot as plt
import joblib

import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random

# -----------------------------
# 1) 种群初始化函数，用于生成一个初始种群
# -----------------------------
def initialize_population(size, num):
    """
    初始化种群
    :param size: 种群大小
    :param num: 仓库数量
    :return: 初始种群
    """
    population = []
    for _ in range(size):
        service = np.random.uniform(0.0, 1.0, size=num)      # 0~1 连续
        price = np.random.uniform(0.5, 10.0, size=num)       # 0.5~10 连续
        population.append({"service": service, "price": price})
    return population


# -----------------------------
# 2) 工具函数：统计、softmax抽样、状态构造
# -----------------------------
def clip_individual(ind, service_low=0.0, service_high=1.0, price_low=0.5, price_high=10.0):
    """
    把个体的连续编码强制裁剪回合法范围，防止下层算子更新把值推到边界之外导致越界
    """
    ind["service"] = np.clip(ind["service"], service_low, service_high)
    ind["price"] = np.clip(ind["price"], price_low, price_high)
    return ind


def decode_open_mask(service_vec, thr=0.5):
    """
    将连续型选址编码 service_vec 按阈值解码为“True-False的开站掩码”。
    规则:
        service_i > thr  => 开站(True)
        service_i <= thr => 关站(False)
    用途:
        - 统计开站比例
        - 只对开站点统计价格离散程度
        - 绘图时高亮开站点
    """
    return (service_vec > thr)


def safe_zscore(x, eps=1e-8):
    """
    对输入数组做标准化：均值0/方差1尺度
    公式:
        z = (x - mean(x)) / (std(x) + eps)
    用途:
        - softmax抽样前先把适应度拉到均值0/方差1避免适应度跨度大导致 softmax 概率塌缩（极端0/1）
    """
    mu = float(np.mean(x))
    std = float(np.std(x))
    return (x - mu) / (std + eps), mu, std


def stable_softmax(logits, T=1.0):
    """
    softmax将一组得分映射为概率分布（这里用np/torch库也可以实现）
    用途:
        - 根据“越差越大”的分数，生成抽样概率
        - 温度T控制分布尖锐程度：
            T小 => 更偏向高分（更容易只抽最差个体）
            T大 => 更均匀（覆盖更多个体）
    """
    # logits: shape (K,)
    z = logits / max(T, 1e-8)
    z = z - np.max(z)  # 数值稳定，避免exp溢出
    e = np.exp(z)
    s = np.sum(e)
    if s <= 0:
        return np.ones_like(logits) / len(logits)
    return e / s


def weighted_sample_without_replacement(prob, k):
    """
    按给定概率 prob 对个体索引进行“无放回抽样”
    用途:
        - 每轮只抽取一批个体应用算子，无放回确保同一轮不会重复抽到同一个个体
    """
    # prob: sum=1
    idx = np.arange(len(prob))
    chosen = np.random.choice(idx, size=k, replace=False, p=prob)
    return chosen


def minmax01(x, eps=1e-8):
    """
    将一组数做 min-max 归一化到 [0,1]。
    用途:
        - 用于状态表示时的归一化处理，用于取分布形态(偏度/峰度)
    """
    x = np.asarray(x, dtype=float)
    mn, mx = np.min(x), np.max(x)
    if mx - mn < eps:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn + eps)


def skew_kurtosis(x, eps=1e-8):
    """
    返回 (skewness, kurtosis_excess) ; 若方差太小则返回 (0,0)
    计算偏度(skewness)与超额峰度(excess kurtosis)。
    步骤:
        1) 标准化 z = (x - mean)/std
        2) skew = E[z^3]
        3) kurt_excess = E[z^4] - 3   (正态分布的超额峰度为0)
    用途:
        - 用于计算状态特征，作为DQN状态输入，让DQN感知种群收敛/发散与极端个体
    """
    x = np.asarray(x, dtype=float)
    m = np.mean(x)
    s = np.std(x)
    if s < eps:
        return 0.0, 0.0
    z = (x - m) / (s + eps)
    skew = float(np.mean(z ** 3))
    kurt_excess = float(np.mean(z ** 4) - 3.0)
    return skew, kurt_excess


def compute_population_diversity_features(population, fitness_values):
    """
    返回状态中的4/5/6类（用峰度+偏度近似特征）。
    """
    K = len(population)
    # 4) 适应度离散程度：fitness -> [0,1] -> skew/kurt
    fit01 = minmax01(fitness_values)
    fit_skew, fit_kurt = skew_kurtosis(fit01)

    # 5) 开站结构多样性：每个个体开站比例 -> [0,1] -> skew/kurt
    open_ratio = []
    for ind in population:
        mask = decode_open_mask(ind["service"])
        open_ratio.append(np.mean(mask.astype(float)))
    open_ratio = np.array(open_ratio)
    open01 = minmax01(open_ratio)  # 本来就在[0,1]，这里仍做minmax稳健处理
    open_skew, open_kurt = skew_kurtosis(open01)

    # 6) 价格向量分散程度：开启站点价格std -> [0,1] -> skew/kurt
    price_std = []
    for ind in population:
        mask = decode_open_mask(ind["service"])
        if np.any(mask):
            price_std.append(float(np.std(ind["price"][mask])))
        else:
            price_std.append(0.0)
    price_std = np.array(price_std)
    pstd01 = minmax01(price_std)
    pstd_skew, pstd_kurt = skew_kurtosis(pstd01)

    return fit_skew, fit_kurt, open_skew, open_kurt, pstd_skew, pstd_kurt


def compute_state_vector(population, fitness_values,
                         improve_hist, stagnation_len, last_action,
                         op_reward_hist, op_success_hist,
                         window=5, eps=1e-8):
    """
    状态向量（按你定义的 8 类信息组织）：
    1) 最近若干步（window）种群均值提升比例的均值
    2) 停滞长度
    3) 当前最优与均值差距比例（若分母<=0则分子分母同时平移）
    4) fitness分布特征：skew/kurt
    5) open_ratio分布特征：skew/kurt
    6) open_price_std分布特征：skew/kurt
    7) 每个算子近window次的平均收益与成功率（初始收益0、成功率100%），这里的平均收益使用裁剪后的奖励R（适应度增长率）来表示
    8) 最近一次动作序号
    """
    K = len(population)
    fitness_values = np.asarray(fitness_values, dtype=float)

    # 进展类（第1/2/3类）
    recent_improve = float(np.mean(improve_hist)) if len(improve_hist) > 0 else 0.0
    best_f = float(np.max(fitness_values))
    mean_f = float(np.mean(fitness_values))
    denom = mean_f
    shift = 0.0
    if denom <= 0:
        shift = -denom + 1e-6
        denom = denom + shift   # 如果分母小于0，则把分母调整至0，分子也加上相同量（相当于做一个平移）
    gap_ratio = float((best_f - mean_f) / (abs(denom) + eps))

    # 种群特征类（第4/5/6类）
    fit_skew, fit_kurt, open_skew, open_kurt, pstd_skew, pstd_kurt = compute_population_diversity_features(
        population, fitness_values
    )

    # 算子记忆类（每个算子：avg_reward, success_rate）
    mem = []
    for a in range(6):
        rh = op_reward_hist[a]
        sh = op_success_hist[a]
        avg_r = float(np.mean(rh)) if len(rh) > 0 else 0.0
        succ = float(np.mean(sh)) if len(sh) > 0 else 1.0  # 初始成功率 100%
        mem.extend([avg_r, succ])

    # 最近动作序号（归一化到[0,1]更稳定）
    last_a_norm = float(last_action / 5.0) if last_action is not None else 0.0

    state = np.array([
        recent_improve,
        float(stagnation_len),
        gap_ratio,
        fit_skew, fit_kurt,
        open_skew, open_kurt,
        pstd_skew, pstd_kurt,
        *mem,
        last_a_norm
    ], dtype=np.float32)

    # 简单裁剪，防止极端值破坏训练
    state = np.clip(state, -10.0, 10.0)
    return state


# -----------------------------
# 3) 上层 DQN：网络 + 回放
# -----------------------------
class QNet(nn.Module):
    def __init__(self, state_dim, action_dim=6, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch_size=16):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (np.stack(s), np.array(a), np.array(r, dtype=np.float32),
                np.stack(s2), np.array(d, dtype=np.float32))

    def __len__(self):
        return len(self.buf)


def huber_loss(td_error, delta=1.0):
    abs_e = torch.abs(td_error)
    quad = torch.minimum(abs_e, torch.tensor(delta, device=td_error.device))
    lin = abs_e - quad
    return 0.5 * quad ** 2 + delta * lin
#   DQN 训练里 TD error 很容易出现 尖峰（比如奖励偶尔很大、Q 值突然发散、目标网络变化导致目标跳动）：
#   用 MSE：大误差会产生非常大的梯度 → 容易梯度爆炸/训练不稳定
#   用 Huber：误差超过 δ 后梯度不再随误差变大 → 更抗“离群点”，更稳


# -----------------------------
# 4) 下层 6 个算子（连续编码）
# -----------------------------
def apply_operator(op_id, i, population, fitness_values,
                   gbest_ind, elite_mean, pbest_ind, last_delta,
                   step_cfg, rng):
    """
    返回 candidate_ind (dict) 和 candidate_delta (dict with service/price delta)
    """
    ind = population[i]
    x = ind["service"].copy()
    y = ind["price"].copy()

    # 参数
    alpha = step_cfg.get("alpha", 0.3)      # 向目标靠近程度
    beta = step_cfg.get("beta", 0.3)         # 惯性
    F = step_cfg.get("F", 0.3)               # 差分强度
    sigma_x = step_cfg.get("sigma_x", 0.08)  # service噪声
    sigma_y = step_cfg.get("sigma_y", 0.5)  # price噪声

    x_new = x.copy()
    y_new = y.copy()

    # if op_id == 0:      # 借鉴粒子群（PSO）
    #     # 1) 向最优个体学习 (gbest)    # 看看能不能优化成粒子群算法的算子
    #     x_new = x + alpha * (gbest_ind["service"] - x)
    #     y_new = y + alpha * (gbest_ind["price"] - y)

    if op_id == 0:  # PSO算子，非常容易收敛（让整个种群趋同，导致失去多样性）陷入局部最优，但适合最后再调用
        # 原方向
        v_x = last_delta[i]["service"]
        v_y = last_delta[i]["price"]

        # PSO超参：惯性 w、个体学习 c1、群体学习 c2
        w = step_cfg.get("pso_w", 0.1)  # 惯性权重
        c1 = step_cfg.get("pso_c1", 0.1)  # 个体项强度
        c2 = step_cfg.get("pso_c2", 0.3)  # 全局项强度

        # 综合速度计算
        v_x_new = w * v_x + c1 * (pbest_ind[i]["service"] - x) + c2 * (gbest_ind["service"] - x)
        v_y_new = w * v_y + c1 * (pbest_ind[i]["price"] - y) + c2 * (gbest_ind["price"] - y)

        # 边界clip限制
        vmax_x = step_cfg.get("pso_vmax_x", 0.2)  # service 的最大步长（0~1空间，0.05~0.2都常见）
        vmax_y = step_cfg.get("pso_vmax_y", 2)  # price 的最大步长（0.5~10空间，0.5~2都可）
        v_x_new = np.clip(v_x_new, -vmax_x, vmax_x)
        v_y_new = np.clip(v_y_new, -vmax_y, vmax_y)
        # 位置更新
        x_new = x + v_x_new
        y_new = y + v_y_new

    elif op_id == 1:    # 借鉴遗传（GA）
        # 2) 交叉算子
        K = len(population)
        # 从除自己 i 以外的个体里随机抽 3 个候选，取其中fitness最大的作为基因交换对象（mate）
        cand_idx = rng.choice([j for j in range(K) if j != i], size=min(3, K-1), replace=False)
        mate_idx = int(cand_idx[np.argmax(fitness_values[cand_idx])])
        mate = population[mate_idx]

        x_m = mate["service"]
        y_m = mate["price"]

        # --- service: 均匀交叉（逐维从父/母拷贝）---
        p_cross = step_cfg.get("p_cross", 0.3)  # p_cross 越大，越容易从 mate 拿基因
        mask = rng.random(size=x.shape) < p_cross
        x_new = x.copy()
        x_new[mask] = x_m[mask]
        # --- price: 算术交叉（blend）---
        # lam ∈ [0,1]，越靠近0.5越像平均，越靠近0/1越像某一方
        lam_low, lam_high = step_cfg.get("lam_low", 0.0), step_cfg.get("lam_high", 0.3)
        lam = float(rng.uniform(lam_low, lam_high))
        y_new = lam * y + (1.0 - lam) * y_m

    elif op_id == 2:    # 比较必要
        # 3) 差分方向学习（DE-step）
        K = len(population)
        idxs = list(range(K))
        idxs.remove(i)
        r1, r2 = rng.choice(idxs, size=2, replace=False)
        x_new = x + F * (population[r1]["service"] - population[r2]["service"])
        y_new = y + F * (population[r1]["price"] - population[r2]["price"])
        # 可选：轻微拉向gbest，提高稳定性
        x_new = x_new + 0.10 * (gbest_ind["service"] - x_new)
        y_new = y_new + 0.10 * (gbest_ind["price"] - y_new)

    elif op_id == 3:    # 比较必要
        # 4) 随机高斯噪声
        x_new = x + rng.normal(0.0, sigma_x, size=x.shape)
        y_new = y + rng.normal(0.0, sigma_y, size=y.shape)

    elif op_id == 4:    # 比较必要
        # 5) 翻转仓库开关状态，推到阈值另一侧  beta == 0.05，用于破坏全局结构
        idx = rng.choice(len(x), size=int(beta*100), replace=False)
        x_new = x.copy()
        # x_new[idx] = 1.0 - x_new[idx]  # 方案1，直接镜像翻转
        x_new[idx] = np.where(x_new[idx] > 0.5, rng.uniform(0.25, 0.4, size=int(beta*100)),
                               rng.uniform(0.6, 0.75, size=int(beta*100)))  # 方案2，更柔一点：把它推到阈值另一侧

    elif op_id == 5:
        # 6) 价格微调，对于已开启站点的 price 随机挑 k 个维度调整
        open_mask = (x > 0.5)
        idx_open = np.where(open_mask)[0]
        y_new = y.copy()

        if len(idx_open) > 0:
            # 选 k 个要微调的开站点
            k_price = int(step_cfg.get("k_price", 3))
            k = min(k_price, len(idx_open))
            j = rng.choice(idx_open, size=k, replace=False)
            # 随机步长&方向
            step_low = float(step_cfg.get("price_step_low", 0.02))
            step_high = float(step_cfg.get("price_step_high", 0.2))
            step = rng.uniform(step_low, step_high, size=k)
            sign = rng.choice([-1.0, 1.0], size=k)
            y_new[j] = y_new[j] + sign * step

    candidate = {"service": x_new, "price": y_new}
    candidate = clip_individual(candidate, 0.0, 1.0, 0.5, 10.0)

    delta = {
        "service": candidate["service"] - x,
        "price": candidate["price"] - y
    }
    return candidate, delta


def compute_elite_mean(population, elite_idx):
    xs = np.stack([population[i]["service"] for i in elite_idx], axis=0)
    ys = np.stack([population[i]["price"] for i in elite_idx], axis=0)
    mean_ind = {"service": np.mean(xs, axis=0), "price": np.mean(ys, axis=0)}
    return clip_individual(mean_ind, 0.0, 1.0, 0.5, 10.0)

# 其它备用/已淘汰算子

    # elif op_id == 1:
    #     # 2) 向精英均值学习
    #     x_new = x + alpha * (elite_mean["service"] - x)
    #     y_new = y + alpha * (elite_mean["price"] - y)
    #
    # elif op_id == 2:
    #     # 3) 向精英均值学习（只更新开/关倾向相反部分）
    #     mask = (x > 0.5) != (elite_mean["service"] > 0.5)
    #     x_new[mask] = x[mask] + alpha * (elite_mean["service"][mask] - x[mask])
    #     y_new[mask] = y[mask] + alpha * (elite_mean["price"][mask] - y[mask])

    # elif op_id == 5:
    #     # 6) 沿上一步方向（惯性）   beta == 0.05
    #     dx = last_delta[i]["service"]
    #     dy = last_delta[i]["price"]
    #     x_new = x + beta * dx
    #     y_new = y + beta * dy
    #
    # elif op_id == 6:
    #     # 7) 沿个体历史最优方向（pbest）
    #     x_new = x + alpha * (pbest_ind[i]["service"] - x)
    #     y_new = y + alpha * (pbest_ind[i]["price"] - y)