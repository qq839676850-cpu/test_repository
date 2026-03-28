# test_hh_with_trained_dqn_finetune.py
from MapMessage import case_generator, calculate_distances, calculate_times, get_profit
import numpy as np
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import matplotlib.pyplot as plt

from hh_dqn_utils import (
    initialize_population, safe_zscore, stable_softmax, weighted_sample_without_replacement,
    compute_state_vector, compute_elite_mean, apply_operator,
    QNet, ReplayBuffer, huber_loss
)


def sample_action_from_qnet(qnet, S_t, device, op_mask=None, temperature=1.0):
    """
    动作选择仍然用 no_grad（省显存+更稳定），但注意：训练更新不在这里做。
    """
    with torch.no_grad():
        qs = qnet(torch.tensor(S_t, device=device).unsqueeze(0)).squeeze(0)
        qs = qs.clone()
        if op_mask is not None and len(op_mask) > 0:
            qs[op_mask] = -1e9
        prob = torch.softmax(qs / max(temperature, 1e-8), dim=0)

        # 兜底：避免 NaN / 全0 / 非法
        if (not torch.isfinite(prob).all()) or float(prob.sum()) <= 1e-12:
            valid = torch.ones_like(prob, dtype=torch.bool)
            if op_mask is not None and len(op_mask) > 0:
                valid[op_mask] = False
            prob = valid.float()
            prob = prob / prob.sum()

        action = int(torch.multinomial(prob, 1).item())
        return action, prob.detach().cpu().numpy()


def main():
    # -------- 固定随机种子：按你的要求 42 --------
    np.random.seed(42)
    torch.manual_seed(42)

    # -------- 读取模型 / scaler --------
    loaded_model = joblib.load('logit_model.joblib')
    load_scaler = joblib.load('logit_scaler.joblib')

    ckpt = torch.load("saved_models/qnet.pt", map_location="cpu")

    warehouse_num = ckpt["warehouse_num"]
    scale_people = ckpt["scale_people"]
    pop_size = ckpt["pop_size"]
    B = ckpt["B"]
    n_elite = ckpt["n_elite"]
    Ts = ckpt["Ts"]
    step_cfg = ckpt["step_cfg"]
    gamma = ckpt["gamma"]
    op_mask = ckpt["op_mask"]

    # 你测试时的迭代次数
    iteration = 2000

    # -------- 生成1个地图case（seed已固定为42）--------
    speed = {'veh_speed': 1, 'people_speed': 0.4}
    cost = {'c_fix': 100, 'c_veh': 0.02}

    customer_coord, warehouse_coord, distribution_coord = case_generator(scale_people, warehouse_num)
    c2w_dist = calculate_distances(customer_coord, warehouse_coord)
    w2d_dist = calculate_distances(warehouse_coord, distribution_coord)
    c2d_time = calculate_times(speed, c2w_dist, w2d_dist)

    # -------- 初始化种群 --------
    population = initialize_population(pop_size, warehouse_num)
    fitness_values = np.array([
        get_profit(w2d_dist, c2d_time, cost, ind["service"], ind["price"], loaded_model, load_scaler)
        for ind in population
    ], dtype=float)

    # -------- 恢复Q网络 --------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    qnet = QNet(ckpt["state_dim"], action_dim=ckpt["action_dim"], hidden=ckpt["hidden"]).to(device)
    qnet.load_state_dict(ckpt["qnet_state_dict"])

    # ✅ 这里不要 eval()：因为要继续训练
    qnet.train()

    # ✅ 目标网络 + 优化器 + 回放池：用于在线微调
    qtar = QNet(ckpt["state_dim"], action_dim=ckpt["action_dim"], hidden=ckpt["hidden"]).to(device)
    qtar.load_state_dict(qnet.state_dict())
    qtar.eval()

    # -------- 在线微调超参（建议比训练小一些）--------
    lr_ft = 0.0001                 # 微调学习率（比训练小）
    batch_size = 16
    buffer_capacity = 512        # 在线学习：buffer不宜太大
    warmup = 64                  # 在线学习：warmup更小
    target_sync = 20             # 更频繁同步
    grad_clip = 5.0

    optim_q = optim.Adam(qnet.parameters(), lr=lr_ft)
    replay = ReplayBuffer(capacity=buffer_capacity)

    # ✅ 探索：测试阶段如果还想学，必须给一定探索
    rho_t = 0.10                 # 随机动作概率（建议 0.05~0.2）
    temperature = 1            # softmax温度（>1更探索）

    # -------- 测试时的内部记忆（用于构造状态）--------
    mem_window = 5
    improve_hist_len = 10
    op_reward_hist = [deque(maxlen=mem_window) for _ in range(7)]
    op_success_hist = [deque(maxlen=mem_window) for _ in range(7)]
    improve_hist = deque(maxlen=improve_hist_len)
    stagnation_len = 0
    last_action = None

    pbest_ind = [{"service": ind["service"].copy(), "price": ind["price"].copy()} for ind in population]
    pbest_fit = fitness_values.copy()
    last_delta = [{"service": np.zeros(warehouse_num), "price": np.zeros(warehouse_num)} for _ in range(pop_size)]

    history_best = []
    prob_history = np.zeros((iteration, 7), dtype=np.float32)

    # ✅ reward 标准化窗口（和你训练脚本思路一致）
    reward_window = deque(maxlen=100)
    reward_window.append(0.0)

    rng = np.random.default_rng(42)

    def P_bad(t, tmax):
        return 0.20 - 0.19 * (t / max(tmax, 1))

    # -------- HH 测试 + 在线微调循环 --------
    for it in range(iteration):
        elite_idx = np.argsort(-fitness_values)[:n_elite]
        elite_mean = compute_elite_mean(population, elite_idx)

        S_t = compute_state_vector(
            population, fitness_values,
            improve_hist, stagnation_len, last_action,
            op_reward_hist, op_success_hist, window=5
        )

        # 抽子群（一样）
        zfit, _, _ = safe_zscore(fitness_values)
        score = -zfit
        prob_bad = stable_softmax(score, T=Ts)
        batch_idx = weighted_sample_without_replacement(prob_bad, B)

        # -------- 选动作：epsilon/softmax 混合探索 --------
        if rng.random() < rho_t:
            # 随机但避开屏蔽算子
            valid_actions = [a for a in range(7) if (op_mask is None or a not in op_mask)]
            action = int(rng.choice(valid_actions))
            pvec = np.zeros(7, dtype=np.float32)
            pvec[action] = 1.0
        else:
            action, pvec = sample_action_from_qnet(
                qnet, S_t, device, op_mask=op_mask, temperature=temperature
            )

        prob_history[it, :] = pvec
        last_action = action

        mean_before = float(np.mean(fitness_values))
        best_before = float(np.max(fitness_values))
        gbest_ind = population[int(np.argmax(fitness_values))]

        # --- 执行算子更新子群 ---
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
                last_delta[idx]["service"] *= 0.9
                last_delta[idx]["price"] *= 0.9

        # -------- 计算奖励（用于在线微调）--------
        mean_after = float(np.mean(fitness_values))
        R_raw = (mean_after - mean_before) / (abs(mean_before) + 1e-8)

        # 你训练里做过的 std 自适应放大（在线微调建议保留）
        reward_window.append(R_raw)
        std_r = float(np.std(reward_window)) + 1e-8
        R_scaled = 1.0 * R_raw / std_r

        # ✅ 你当前偏好“不惩罚”，这里保持非负
        R = float(np.clip(R_scaled, 0.0, 1.0))

        # 更新状态历史（用于下一步状态构造）
        improve_hist.append(R_raw)
        best_after = float(np.max(fitness_values))
        stagnation_len = 0 if best_after > best_before else stagnation_len + 1

        success_flag = 1.0 if R_raw > 0 else 0.0
        op_reward_hist[action].append(R)
        op_success_hist[action].append(success_flag)

        # -------- 构造 S_{t+1} 并写入 replay --------
        S_t1 = compute_state_vector(
            population, fitness_values,
            improve_hist, stagnation_len, last_action,
            op_reward_hist, op_success_hist, window=5
        )

        done = (it == iteration - 1)
        replay.push(S_t, action, R, S_t1, done)

        # -------- 在线训练一步：Double DQN + Huber --------
        if len(replay) >= max(warmup, batch_size):
            s, a, r, s2, d = replay.sample(batch_size=batch_size)

            s = torch.tensor(s, device=device)
            a = torch.tensor(a, device=device, dtype=torch.long).unsqueeze(1)
            r = torch.tensor(r, device=device).unsqueeze(1)
            s2 = torch.tensor(s2, device=device)
            d = torch.tensor(d, device=device).unsqueeze(1)

            # Q(s,a)
            q_sa = qnet(s).gather(1, a)

            # Double DQN target
            with torch.no_grad():
                a2 = torch.argmax(qnet(s2), dim=1, keepdim=True)
                q_next = qtar(s2).gather(1, a2)
                y = r + gamma * (1.0 - d) * q_next

            td = q_sa - y
            loss = huber_loss(td, delta=1.0).mean()

            optim_q.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qnet.parameters(), grad_clip)
            optim_q.step()

            # 同步 target
            if (it % target_sync) == 0:
                qtar.load_state_dict(qnet.state_dict())

        # -------- 记录输出 --------
        history_best.append(float(np.max(fitness_values)))
        if it % 50 == 0:
            print(f"[Test+FT] iter {it}/{iteration} | best={history_best[-1]:.6f} | R={R:.4f} | op={action+1}")

    # -------- 输出最优 --------
    best_idx = int(np.argmax(fitness_values))
    best_ind = population[best_idx]
    print("[Test+FT] Best fitness:", float(np.max(fitness_values)))
    print("[Test+FT] Best service head:", best_ind["service"][:5])
    print("[Test+FT] Best price head:", best_ind["price"][:5])

    # ✅ 保存微调后的模型（不覆盖原模型）
    finetune_ckpt = dict(ckpt)
    finetune_ckpt["qnet_state_dict"] = qnet.state_dict()
    finetune_ckpt["finetuned_on_case_seed"] = 42
    finetune_ckpt["finetune_lr"] = lr_ft
    torch.save(finetune_ckpt, "saved_models/qnet_finetuned_case42.pt")
    print("[Test+FT] Saved finetuned model to saved_models/qnet_finetuned_case42.pt")

    # 曲线
    plt.figure(figsize=(10, 3))
    plt.plot(history_best)
    plt.title("Best fitness over iterations (test + online finetune)")
    plt.grid(True)
    plt.show()

    # 概率曲线
    plt.figure(figsize=(12, 4))
    x = np.arange(iteration)
    for a in range(7):
        plt.plot(x, prob_history[:, a], label=f"Op{a+1}")
    plt.title("DQN softmax action probability (test + online finetune)")
    plt.xlabel("Iteration")
    plt.ylabel("Probability")
    plt.grid(True)
    plt.legend(ncol=7, fontsize=9)
    plt.show()


if __name__ == "__main__":
    main()
