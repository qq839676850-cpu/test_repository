import numpy as np
import pandas as pd

# 模型系数（来自你的Logit回归结果）
beta_time = -0.4727       # 对 √Time 的系数
beta_fee = -1.4489        # 对配送费用的系数

# 定义时效水平（单位：小时）
time_levels = [0.5, 1.0, 1.5, 2.0]

# 计算每个时效水平下的边际效用
def marginal_utility_of_time(t):
    return -beta_time * 0.5 / np.sqrt(t)  # dU/dTime

# 计算WTP（边际支付意愿）
def wtp(t):
    return marginal_utility_of_time(t) / abs(beta_fee)

# 构建结果表
results = []
for t in time_levels:
    mu = marginal_utility_of_time(t)
    w = wtp(t)
    results.append({
        "配送时效（小时）": t,
        "边际效用 dU/dTime": mu,
        "WTP（元）": round(w, 2)
    })

# 输出为DataFrame
df = pd.DataFrame(results)
print(df)
