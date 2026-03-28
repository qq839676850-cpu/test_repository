import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, recall_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from statsmodels.stats.outliers_influence import variance_inflation_factor

# 设置随机种子以确保结果可复现
np.random.seed(42)

# Excel 路径
excel_path = r"G:\LRP\毕业论文-问卷数据（双选版）-时间.配送价格.原价.商品类型.xlsx"  # 修改为你的文件名
df_raw = pd.read_excel(excel_path, sheet_name="数据处理-双选版")
# excel_path = r"G:\LRP\毕业论文-问卷数据（三选版）-时间.配送价格.原价.商品类型.xlsx"  # 修改为你的文件名
# df_raw_2 = pd.read_excel(excel_path, sheet_name="数据处理-三选版")
# df = df_raw[df_raw["商品类型"] == "生鲜"].reset_index(drop=True)
df = df_raw

# 类别变量处理：对“商品类型”进行 One-Hot 编码
df_encoded = pd.get_dummies(df, columns=["商品类型"], drop_first=True)
# 添加非线性特征 & 交互项
df_encoded["运费_平方"] = df_encoded["选择的运费"] ** 2
df_encoded["运费_立方"] = df_encoded["选择的运费"] ** 3
df_encoded["时效_开方"] = df_encoded["选择的时效"].apply(lambda x: x**0.5 if x >= 0 else 0)
df_encoded["原价X时效"] = df_encoded["原价"] * df_encoded["选择的时效"]
df_encoded["原价X运费"] = df_encoded["原价"] * df_encoded["选择的运费"]
df_encoded["时效X运费"] = df_encoded["选择的时效"] * df_encoded["选择的运费"]
df_encoded["原价/运费"] = df["原价"] / df["选择的运费"]
df_encoded["时效/原价"] = df["选择的时效"] / df["原价"]

# 构造最终特征列表
# feature_cols = (["时效_开方", "选择的运费", "原价"])
feature_cols = (["原价", "时效_开方", "选择的运费"])
#                 + [col for col in df_encoded.columns if col.startswith("商品类型_")])


# # 计算 VIF
# X = df_encoded[(["原价/运费", "时效_开方", "选择的运费"])]  # feature_cols 是你用的变量列表
# vif_data = pd.DataFrame()
# vif_data["变量名"] = X.columns
# vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
# print(vif_data)

# 标准化处理（注意 df_encoded 用的是编码后的版本）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_encoded[feature_cols])
X_scaled = sm.add_constant(X_scaled)  # 添加常数项截距

# 因变量
y = df_encoded["y"]
class_counts = Counter(y)   # 平衡样本分布的偏态
weight_0 = 1.0 / class_counts[0]
weight_1 = 1.0 / class_counts[1]
# 创建权重列
weights = y.apply(lambda v: weight_0 if v == 0 else weight_1)

# 使用KFold实现十折交叉验证
kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)    # 使用“分层K折交叉验证”代替普通KFold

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

    # 训练逻辑回归模型
    model_cv = sm.Logit(y_train, X_train)
    # result_cv = model_cv.fit(freq_weights=weights, disp=False)
    result_cv = model_cv.fit(freq_weights=weights[train_index], disp=False)

    # 预测
    y_pred_prob = result_cv.predict(X_test)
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


model = sm.Logit(y, X_scaled)
# result_model = model.fit(freq_weights=weights)  # 完整的模型训练
result_model = model.fit(freq_weights=weights, disp=False)

# 预测最终模型的概率
y_pred_prob_final = result_model.predict(X_scaled)
y_pred_final = (y_pred_prob_final > 0.5).astype(int)
print(result_model.summary())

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
plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')  # 参考线
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()

#joblib.dump(result_model, 'logit_model.joblib')
#joblib.dump(scaler, 'logit_scaler.joblib')
