import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

# ---------------------------
# 1. 读取 CSV 文件和日期解析
df = pd.read_csv("LBMA-GOLD.csv", header=None, names=["Date", "Price"])


def parse_mixed_date(date_str):
    try:
        return pd.to_datetime(date_str, format='%Y/%m/%d')  # 尝试 YYYY/MM/DD 格式
    except ValueError:
        try:
            return pd.to_datetime(date_str, format='%m/%d/%y')  # 尝试 M/D/YY 格式
        except ValueError:
            return pd.NaT


df["Date"] = df["Date"].apply(parse_mixed_date)
df = df.dropna(subset=["Date"])
df.sort_values("Date", inplace=True)
df.reset_index(drop=True, inplace=True)
df.index = np.arange(1, len(df) + 1)

# ---------------------------
# 确保 Price 为数值型
df["Price"] = pd.to_numeric(df["Price"], errors='coerce')
df = df.dropna(subset=["Price"])

# ---------------------------
# 2. 对价格数据进行预处理（去均值）便于CEEMDAN分解
price_series = df["Price"].values
price_series = price_series - np.mean(price_series)

# ---------------------------
# 3. CEEMDAN 分解（使用 PyEMD），分解出7个分量
from PyEMD import CEEMDAN

ceemdan = CEEMDAN(trials=100, noise_width=0.2, max_imf=7)
imfs = ceemdan(price_series)

n_imfs = imfs.shape[0]
print("实际分解出的 IMF 数量:", n_imfs)

if n_imfs < 7:
    pad = np.zeros((7 - n_imfs, imfs.shape[1]))
    imfs = np.vstack((imfs, pad))
elif n_imfs > 7:
    imfs = imfs[:7, :]

for i in range(7):
    df[f'CEEMDAN_{i + 1}'] = imfs[i]

# ---------------------------
# 4. 计算其他指标

df['MA_3'] = df["Price"].rolling(window=3, min_periods=1).mean()
df['MA_week'] = df["Price"].rolling(window=7, min_periods=1).mean()
df['MA_month'] = df["Price"].rolling(window=30, min_periods=1).mean()

df['var_3'] = df['Price'].rolling(window=3, min_periods=3).var().fillna(0)
df['var_week'] = df['Price'].rolling(window=7, min_periods=7).var().fillna(0)
df['var_month'] = df['Price'].rolling(window=30, min_periods=30).var().fillna(0)

delta = df['Price'].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.rolling(window=14, min_periods=14).mean()
avg_loss = loss.rolling(window=14, min_periods=14).mean()
rsi = 100 * avg_gain / (avg_gain + avg_loss)
df['RSI_14'] = rsi.fillna(0)
# ---------------------------
# 8. 计算皮尔逊相关系数（指标与价格的相关性）
correlations = df.corr()['Price']
print("皮尔逊相关系数（各指标与价格的相关性）：")
print(correlations)

# 绘制相关性条形图
correlations.drop('Price').plot(kind='bar', figsize=(10,5), title="各指标与价格的皮尔逊相关系数")
plt.ylabel("相关系数")
plt.show()



# # ---------------------------
# # 5. 构造回归任务目标：预测下一日价格
# df['target_reg'] = df['Price'].shift(-1)
# df = df.dropna(subset=['target_reg'])
#
# # 选择特征（不包含原始价格和日期）
# feature_cols = ['CEEMDAN_1', 'CEEMDAN_2', 'CEEMDAN_3', 'CEEMDAN_4', 'CEEMDAN_5',
#                 'CEEMDAN_6', 'CEEMDAN_7', 'MA_3', 'MA_week', 'MA_month', 'var_3', 'var_week', 'var_month', 'RSI_14']
# features = df[feature_cols].values
# targets = df['target_reg'].values
#
# # ---------------------------
# # 6. 构造滑动窗口时序样本
# # 例如：使用过去10天的特征预测第11天的价格
# sequence_length = 10
# X_seq = []
# y_seq = []
# for i in range(len(features) - sequence_length):
#     X_seq.append(features[i:i + sequence_length])
#     y_seq.append(targets[i + sequence_length])
# X_seq = np.array(X_seq)  # (样本数, 序列长度, 特征数)
# y_seq = np.array(y_seq)  # (样本数,)
#
# # 划分训练集和测试集（例如 80% 训练，20% 测试）
# train_ratio = 0.8
# train_size = int(len(X_seq) * train_ratio)
# X_train = X_seq[:train_size]
# y_train = y_seq[:train_size]
# X_test = X_seq[train_size:]
# y_test = y_seq[train_size:]
#
# # ---------------------------
# # 7. 定义 PyTorch 数据集和 DataLoader
# import torch
# from torch.utils.data import Dataset, DataLoader
#
#
# class TimeSeriesDataset(Dataset):
#     def __init__(self, X, y):
#         self.X = torch.tensor(X, dtype=torch.float32)
#         self.y = torch.tensor(y, dtype=torch.float32)
#
#     def __len__(self):
#         return len(self.X)
#
#     def __getitem__(self, idx):
#         return self.X[idx], self.y[idx]
#
#
# train_dataset = TimeSeriesDataset(X_train, y_train)
# test_dataset = TimeSeriesDataset(X_test, y_test)
#
# batch_size = 32
# train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
# test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
#
# # ---------------------------
# # 8. 定义 Bi-LSTM 回归模型
# import torch.nn as nn
# import torch.optim as optim
#
#
# class BiLSTM(nn.Module):
#     def __init__(self, input_dim, hidden_dim, num_layers, output_dim, bidirectional=True):
#         super(BiLSTM, self).__init__()
#         self.hidden_dim = hidden_dim
#         self.num_layers = num_layers
#         self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True,
#                             bidirectional=bidirectional)
#         lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
#         self.fc = nn.Linear(lstm_output_dim, output_dim)
#
#     def forward(self, x):
#         lstm_out, _ = self.lstm(x)
#         # 取序列最后一个时刻的输出作为预测依据
#         out = lstm_out[:, -1, :]
#         out = self.fc(out)
#         return out
#
#
# input_dim = len(feature_cols)
# hidden_dim = 64
# num_layers = 2
# output_dim = 1  # 回归输出一个连续值
#
# model = BiLSTM(input_dim, hidden_dim, num_layers, output_dim, bidirectional=True)
#
# # ---------------------------
# # 9. 定义损失函数和优化器（回归任务使用MSELoss）
# criterion = nn.MSELoss()
# optimizer = optim.Adam(model.parameters(), lr=0.001)
#
# # ---------------------------
# # 10. 训练模型并在测试集上评估（采用RMSE作为指标）
# num_epochs = 50
# for epoch in range(num_epochs):
#     model.train()
#     train_loss = 0.0
#     for batch_X, batch_y in train_loader:
#         optimizer.zero_grad()
#         outputs = model(batch_X).squeeze()  # 输出 shape: (batch,)
#         loss = criterion(outputs, batch_y)
#         loss.backward()
#         optimizer.step()
#         train_loss += loss.item() * batch_X.size(0)
#     train_loss /= len(train_dataset)
#
#     # 在测试集上评估
#     model.eval()
#     test_loss = 0.0
#     with torch.no_grad():
#         for batch_X, batch_y in test_loader:
#             outputs = model(batch_X).squeeze()
#             loss = criterion(outputs, batch_y)
#             test_loss += loss.item() * batch_X.size(0)
#     test_loss /= len(test_dataset)
#     rmse = np.sqrt(test_loss)
#
#     print(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}, RMSE: {rmse:.4f}")
#
# print("Final Test RMSE: {:.4f}".format(rmse))
