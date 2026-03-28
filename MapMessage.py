import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
import pandas as pd

def case_generator(scale_people, warehouse_num):
    """
    该方法生成一个在0~1范围的城市，划分了高中低城市区域，密度越高越靠近城市中心
    根据城市中心，按均匀分布生成客户点
    按照生成的客户点，使用K-means聚类得到前置仓区位
    在距离城市中心最远的低密度区域中，随机生成一个集散中心
    :param seed: 生产种子
    :param scale_people: 人数缩放因子
    :param warehouse_num: 聚类生成的前置仓数量
    :return:
    """

    plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

    # scale_people 人数缩放因子，用于计算各密度的人群数量
    high = 90 * scale_people
    mid = 60 * scale_people
    low = 30 * scale_people

    # 定义密度区块（10块），并随机划分区域
    regions = [
        {"type": "high", "count": high},
        {"type": "high", "count": high},
        {"type": "high", "count": high},
        {"type": "medium", "count": mid},
        {"type": "medium", "count": mid},
        {"type": "medium", "count": mid},
        {"type": "low", "count": low},
        {"type": "low", "count": low},
        {"type": "low", "count": low},
        {"type": "low", "count": low}
    ]

    # 让高密度区块更接近城市中心 (0.5, 0.5)，低密度区域更远
    high_density_centers = np.random.normal(loc=0.5, scale=0.1, size=(3, 2))  # 高密度区域靠近中心，使用低标准差的正态分布
    medium_density_centers = np.random.normal(loc=0.5, scale=0.3, size=(3, 2))  # 中密度稍远，使用中标准差的正态分布
    low_density_centers = np.random.uniform(low=0.0, high=1.0, size=(4, 2))  # 低密度更远，使用均匀分布

    region_centers = np.vstack([high_density_centers, medium_density_centers, low_density_centers])

    # 让高密度区域面积较小，低密度区域面积较大
    region_sizes = [0.1, 0.1, 0.1, 0.12, 0.12, 0.12, 0.25, 0.25, 0.25, 0.25]

    # 生成客户点
    customer_points = []
    scale_region = 2  # 区域缩放因子

    for i, region in enumerate(regions):
        center_x, center_y = region_centers[i]
        size = region_sizes[i] * scale_region  # 控制分布范围
        points = np.random.uniform(
            low=[center_x - size, center_y - size],
            high=[center_x + size, center_y + size],
            size=(region["count"], 2)  # 让点更均匀分布
        )
        customer_points.append(points)

    customer_points = np.vstack(customer_points)  # 合并所有点

    # 生成前置仓（K-Means 聚类）
    kmeans = KMeans(n_clusters=warehouse_num, random_state=42, n_init=10)
    kmeans.fit(customer_points)
    warehouse_points = kmeans.cluster_centers_

    # 生成郊区配送中心（1~2个）
    # 计算所有区域的中心点的平均位置（城市中心的大致位置）
    city_center = np.mean(region_centers, axis=0)
    # 计算每个低密度区域与城市中心的欧几里得距离
    distances = np.linalg.norm(low_density_centers - city_center, axis=1)
    # 选择最远的低密度区域（索引）
    farthest_index = np.argmax(distances)
    farthest_low_density_center = low_density_centers[farthest_index]
    # 在这个最远的低密度区域附近生成配送中心
    distribution_centers = farthest_low_density_center + (np.random.rand(1, 2) - 0.5) * 0.2

    # # 绘制图像
    # plt.figure(figsize=(8, 8))
    # plt.scatter(customer_points[:, 0], customer_points[:, 1], c='lightblue', s=10, label="客户点")
    # plt.scatter(warehouse_points[:, 0], warehouse_points[:, 1], c='red', marker='s', s=10, label="前置仓")
    # plt.scatter(distribution_centers[:, 0], distribution_centers[:, 1], c='black', marker='X', s=150, label="配送中心")
    # plt.legend()
    # plt.title("城市客户点、前置仓和配送中心的分布")
    # plt.show()

    return customer_points, warehouse_points, distribution_centers


def calculate_distances(listA_coord, listB_coord):
    # 计算类别A的数据点到类别B的数据点的欧氏距离
    delta_cw = listA_coord[:, np.newaxis, :] - listB_coord[np.newaxis, :, :]  # 广播机制
    dist = np.sqrt(np.sum(delta_cw ** 2, axis=2))
    return dist  # dist[i,j]表示类A数据的第i个点到类B数据的第j个点的距离


def calculate_times(speed, dist1, dist2):

    # 第一阶段：计算客户到仓库的时间
    delivery_time = dist1 / speed['people_speed']
    # 第二阶段：计算仓库到配送中心的时间，并广播到 c2w_time 的每个 j 列
    veh_time = dist2 / speed['veh_speed']    # 形状为 (j, 1)
    delivery_time += veh_time.T        # 广播相加，形状为 (i, j)

    return delivery_time


def get_profit(dist1, delivery_time, cost, service, price, model, scaler):

    mask_delivery_time = delivery_time.copy()
    for j in range(len(service)):
        if service[j] <= 0.5:
            mask_delivery_time[:, j] = 100  # 将第 j 列置为 100（一个非常久的时间）

    customer_time = np.min(mask_delivery_time, axis=1)                       # 客户匹配最近时间
    # print(f"小时达概率：{customer_time[customer_time < 1].mean():.4f}")   # 准时率

    customer_warehouse = np.argmin(mask_delivery_time, axis=1)          # 客户匹配最近时间的对应前置仓
    customer_price = price[customer_warehouse]                          # 客户匹配对应前置仓的对应价格

    time_feat = customer_time ** (1/2)
    price_feat = customer_price    # 构建特征
    constprice_feat = np.full_like(time_feat, 75)

    data = np.column_stack((constprice_feat, time_feat, price_feat))
    columns = ["原价", "时效_开方", "选择的运费"]
    data_df = pd.DataFrame(data, columns=columns)


    # ✅ 注意：预测阶段不能重新fit，只能transform
    feature_scaled = scaler.transform(data_df)
    # data_scaled_const = sm.add_constant(feature_scaled)
    data_scaled_const = sm.add_constant(feature_scaled, has_constant='add')
    y = model.predict(data_scaled_const)
    # 预测当前组合下，每个客户选择服务的概率

    # y = model.predict_proba(feature_scaled)[:, 1] # xgboost用这个
    # print(f"客户平均吸引力：{y.mean():.4f}")

    expected_revenue = sum(y * customer_price)

    fix_cost = sum(service)

    # 计算每个前置仓的期望订单量
    warehouse_load = np.zeros(len(service))
    for i, j in enumerate(customer_warehouse):
        j = int(j)  # 确保 j 是整数
        warehouse_load[j] += y[i]  # 将 y 的第 i 个值加到 A 的第 j 个位置

    load_cost = 0
    for i in range(len(service)):
        load_cost += dist1[i, 0] * warehouse_load[i]

    target_v = expected_revenue - cost['c_fix'] * fix_cost - cost['c_veh'] * load_cost

    return target_v

