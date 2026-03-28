import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, recall_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

# 设置随机种子以确保结果可复现
np.random.seed(42)

# # 样本数
# n_samples = 3200
#
# # 生成原始特征：时间 (X1) 和价格 (X2)，确保为正数
# time_raw = np.abs(np.random.randn(n_samples)) * 1.5 + 0.5  # 时间数据
# price_raw = np.abs(np.random.randn(n_samples)) * 6 + 2  # 价格数据
#
# # 特征转换（可以调整以优化 Y = 0.5 的情况）
# time_feat = np.sqrt(time_raw)  # 取平方根，使其与 y 呈线性关系
# price_feat = price_raw**2  # 取对数，避免价格的极端值影响
#
# # 设定模型参数
# beta_0 = 2.569  # 截距
# beta_1 = -0.3  # 时间原始数据系数
# beta_2 = -0.3  # 价格原始数据系数
# beta_3 = -0.5  # 时间特征系数
# beta_4 = -0.1  # 价格特征系数
#
# # 计算线性组合（加入噪声）
# # noise = np.random.randn(n_samples) * 1
# noise = np.random.exponential(scale=5, size=n_samples) - 1
# linear_comb = beta_0 + beta_1 * time_raw + beta_2 * price_raw + beta_3 * time_feat + beta_4 * price_feat + noise
#
# # beta_0 = 1.569  # 截距
# # linear_comb = beta_0 + beta_3 * time_feat + beta_4 * price_feat + noise
#
# # 计算选择概率（使用 Sigmoid 函数）
# prob_y = 1 / (1 + np.exp(-linear_comb))
#
# # 基于0.5阈值生成二元分类目标变量 y
# y = (prob_y > np.random.rand(n_samples)).astype(np.int64)
# neg, pos = np.bincount(y)
# print("样本0的数量:", neg)
# print("样本1的数量:", pos)
#
# scale_pos_weight = neg / pos  # 让 y=1 的样本重要性提高
#
# # 构建DataFrame
# df = pd.DataFrame({
#     "time_raw": time_raw,
#     "price_raw": price_raw,
#     "time_feat": time_feat,
#     "price_feat": price_feat,
#     "linear_comb": linear_comb,
#     "prob_y": prob_y,
#     "y": y
# })
#
# # 数据标准化（建模前处理）
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(df[['time_raw', 'price_raw', 'time_feat', 'price_feat']])
# # 注意：XGBoost 不需要额外添加常数项

excel_path = r"G:\LRP\毕业论文-问卷数据（双选版）-时间.配送价格.原价.商品类型.xlsx"  # 修改为你的文件名
df = pd.read_excel(excel_path, sheet_name="数据处理-双选版")

# 类别变量处理：对“商品类型”进行 One-Hot 编码
df_encoded = pd.get_dummies(df, columns=["商品类型"], drop_first=True)

# 构造自变量列表（包括原价、选择的运费、选择的时效 + One-Hot 后的商品类型列）
feature_cols = ["原价", "选择的运费", "选择的时效"] + [col for col in df_encoded.columns if col.startswith("商品类型_")]

# 标准化处理（注意 df_encoded 用的是编码后的版本）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_encoded[feature_cols])

# 因变量
y = df_encoded["y"]
neg, pos = np.bincount(y)   # 计算权重比
scale_pos_weight = neg / pos

# 使用KFold实现十折交叉验证
kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# 创建存储评估指标的列表
accuracy_list = []
roc_auc_list = []
precision_list = []
recall_list = []
fpr_list = []
f1_list = []

fold = 1
for train_index, test_index in kf.split(X_scaled, y):
    # 训练集 & 测试集
    X_train, X_test = X_scaled[train_index], X_scaled[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    # 训练 XGBoost 分类器
    model_cv = XGBClassifier(random_state=40,
                             learning_rate=0.02,
                             n_estimators=300,
                             max_depth=5,
                             gamma=0.2,
                             min_child_weight=10,
                             scale_pos_weight=scale_pos_weight,
                             eval_metric='logloss')
    model_cv.fit(X_train, y_train)

    # 预测
    y_pred_prob = model_cv.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_prob > 0.5).astype(int)  # 阈值 0.5 进行分类

    # 计算评估指标
    acc = accuracy_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_pred_prob)

    conf_matrix = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = conf_matrix.ravel()
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    fpr = fp / (fp + tn)
    f1 = 2 * ((precision*recall) / (precision+recall))

    # 存储结果
    accuracy_list.append(acc)
    roc_auc_list.append(auc_score)
    recall_list.append(recall)
    precision_list.append(precision)
    f1_list.append(f1)
    fpr_list.append(fpr)

    print(f"Fold {fold}: 准确率 = {acc:.4f}, AUC = {auc_score:.4f}, "
          f"F1-score = {f1:.4f}, 精确率 = {precision:.4f}, 召回率 = {recall:.4f}, 假阳率 = {fpr:.4f}")
    fold += 1


# 输出平均评估结果
print(f"十折交叉验证结果：平均准确率: {np.mean(accuracy_list):.4f}, 平均AUC: {np.mean(roc_auc_list):.4f}, "
      f"平均F1-score: {np.mean(f1_list):.4f}, 平均精确率: {np.mean(precision_list):.4f}, "
      f"平均召回率: {np.mean(recall_list):.4f}, 假阳率 = {np.mean(fpr_list):.4f}")


# 在整个数据集上训练最终的 XGBoost 模型
model_final = XGBClassifier(random_state=42,
                            learning_rate=0.02,
                            n_estimators=300,
                            max_depth=5,
                            gamma=0.2,
                            min_child_weight=20,
                            scale_pos_weight=scale_pos_weight,
                            eval_metric='logloss')
model_final.fit(X_scaled, y)

# 预测最终模型的概率与类别
y_pred_prob_final = model_final.predict_proba(X_scaled)[:, 1]
y_pred_final = (y_pred_prob_final > 0.5).astype(int)

# 输出特征重要性
feature_importance = model_final.get_booster().get_score(importance_type='weight')
print("特征重要性:", feature_importance)

acc = accuracy_score(y, y_pred_final)
auc_score = roc_auc_score(y, y_pred_prob_final)
f1 = f1_score(y, y_pred_final)
recall = recall_score(y, y_pred_final)

# 计算混淆矩阵
conf_matrix = confusion_matrix(y, y_pred_final)
tn, fp, fn, tp = conf_matrix.ravel()
precision = tp / (tp + fp)
tpr = tp / (tp + fn)
fpr = fp / (fp + tn)
print(f"\n最终模型效果：")
print(f"准确率: {acc:.4f}")
print(f"ROC AUC: {auc_score:.4f}")
print(f"F1-score: {f1:.4f}")
print(f"精确率(precision): {precision:.4f}")
print(f"召回率 (TPR): {tpr:.4f}")
print(f"假阳性率 (FPR): {fpr:.4f}")


# ----------   --绘图--   -----------


# 绘制混淆矩阵
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["Class 0", "Class 1"], yticklabels=["Class 0", "Class 1"])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()

# 计算 ROC 曲线
fpr, tpr, _ = roc_curve(y, y_pred_prob_final)
roc_auc = auc(fpr, tpr)

# 绘制 ROC 曲线
plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')  # 参考线
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()

joblib.dump(model_final, 'xgboost_model.joblib')