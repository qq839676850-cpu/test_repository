import pandas as pd

# 读取主表和数据表
excel_path = "G:\LRP\毕业论文-问卷数据（三选版）-时间.配送价格.原价.商品类型.xlsx"
main_df = pd.read_excel(excel_path, sheet_name="问卷设计")
data_df_1 = pd.read_excel(excel_path, sheet_name="v1数据")
data_df_2 = pd.read_excel(excel_path, sheet_name="v2数据")
data_df_3 = pd.read_excel(excel_path, sheet_name="v3数据")

# 统一列名（建议手动检查列名是否与以下一致）
main_df.columns = [col.strip() for col in main_df.columns]
data_df_1.columns = [col.strip() for col in data_df_1.columns]
data_df_2.columns = [col.strip() for col in data_df_2.columns]
data_df_3.columns = [col.strip() for col in data_df_3.columns]

gender_map = {
    1: "男",
    2: "女"
}
age_map = {
    1: "0~20",
    2: "21~25",
    3: "26~30",
    4: "31~35",
    5: "36~40",
    6: "41~45",
    7: "46~50",
    8: "51~60",
    9: "60+"
}
edu_map = {
    1: "小学",
    2: "初中",
    3: "普高/中专/职校",
    4: "大专",
    5: "本科",
    6: "硕士",
    7: "博士"
}
family_map = {
    1: "1人",
    2: "2人",
    3: "3人",
    4: "4人",
    5: "5人及以上"
}
city_map = {
    1: "（新）一线城市",
    2: "二线城市",
    3: "三线城市",
    4: "四线城市"
}
freq_map = {
    1: "从未使用过",
    2: "1月1次",
    3: "1周一次",
    4: "1周3次",
    5: "1周5+次"
}

# 结果列表
results = []
def flag_identify(results, version, product_type, price,
                  freight_A, time_A, freight_B, time_B,
                  row, gender_m, age_m, edu_m, family_m, city_m, freq_m,
                  flag_1, flag_2):
    results.append({
        "问卷版本": version,
        "商品类型": product_type,
        "原价": price,
        "选择的运费": freight_A,
        "选择的时效": time_A,
        "性别": gender_m.get(row["T1"]),
        "年龄": age_m.get(row["T2"]),
        "学历": edu_m.get(row["T3"]),
        "同居人数": family_m.get(row["T4"]),
        "城市等级": city_m.get(row["T5"]),
        "使用频率": freq_m.get(row["T6"]),
        "类别-外卖": row["T7_1"],
        "类别-生鲜": row["T7_2"],
        "类别-药品": row["T7_3"],
        "类别-日用品": row["T7_4"],
        "类别-数码设备": row["T7_5"],
        "类别-从未使用": row["T7_6"],
        "y": flag_1
    })
    results.append({
        "问卷版本": version,
        "商品类型": product_type,
        "原价": price,
        "选择的运费": freight_B,
        "选择的时效": time_B,
        "性别": gender_m.get(row["T1"]),
        "年龄": age_m.get(row["T2"]),
        "学历": edu_m.get(row["T3"]),
        "同居人数": family_m.get(row["T4"]),
        "城市等级": city_m.get(row["T5"]),
        "使用频率": freq_m.get(row["T6"]),
        "类别-外卖": row["T7_1"],
        "类别-生鲜": row["T7_2"],
        "类别-药品": row["T7_3"],
        "类别-日用品": row["T7_4"],
        "类别-数码设备": row["T7_5"],
        "类别-从未使用": row["T7_6"],
        "y": flag_2
    })

def data_df_process(data_df, gender_m, age_m, edu_m, family_m, city_m, freq_m):

    # 遍历数据表中的每一行（每个答卷）
    for _, row in data_df.iterrows():
        version = row["问卷版本"]

        for q in ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"]:
            choice = row[q]

            # 找到主表中对应的题目设置
            condition = (main_df["问卷版本"] == version) & (main_df["题号"] == q)
            question_info = main_df[condition].iloc[0]

            # 提取通用信息
            product_type = question_info["商品类型"]
            price = question_info["原价"]

            freight_A = question_info["选项A运费"]
            time_A = question_info["选项A时效"]
            freight_B = question_info["选项B运费"]
            time_B = question_info["选项B时效"]

            if choice == 1:
                flag_identify(results, version, product_type, price,
                              freight_A, time_A, freight_B, time_B,
                              row, gender_m, age_m, edu_m, family_m, city_m, freq_m,
                              1, 0)
            elif choice == 2:
                flag_identify(results, version, product_type, price,
                              freight_A, time_A, freight_B, time_B,
                              row, gender_m, age_m, edu_m, family_m, city_m, freq_m,
                              0, 1)
            elif choice == 3:
                flag_identify(results, version, product_type, price,
                              freight_A, time_A, freight_B, time_B,
                              row, gender_m, age_m, edu_m, family_m, city_m, freq_m,
                              0, 0)


data_df_process(data_df_1, gender_map, age_map, edu_map, family_map, city_map, freq_map)
data_df_process(data_df_2, gender_map, age_map, edu_map, family_map, city_map, freq_map)
data_df_process(data_df_3, gender_map, age_map, edu_map, family_map, city_map, freq_map)
# 构建最终DataFrame并保存
result_df = pd.DataFrame(results)
result_df.to_excel("问卷转换结果-三选版.xlsx", index=False)

print("✅ 数据处理完成，已保存为问卷转换结果.xlsx")
