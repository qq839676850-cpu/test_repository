# # loss收敛图
# import pandas as pd
# import matplotlib as mpl
# import matplotlib.pyplot as plt
#
# # =============================
# # 1) 全局字体：英文 Times New Roman + 中文宋体/微软雅黑兜底
# # =============================
# mpl.rcParams['axes.unicode_minus'] = False
# mpl.rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei', 'Arial Unicode MS']
# mpl.rcParams['font.serif'] = ['Times New Roman']
#
# # =============================
# # 2) 读取 Excel（改成你的路径/Sheet）
# # =============================
# xlsx_path = r"G:\LRP\毕业论文实验数据.xlsx"      # TODO: 改成你的Excel路径
# sheet_name = "模型Loss和验证集的收敛曲线"
# df = pd.read_excel(xlsx_path, sheet_name=sheet_name)
#
# # 兼容列名（按你给的三列）
# x = df["实例个数"].astype(int).to_numpy()
# td = df["TD误差(聚合)"].astype(float).to_numpy()
# hub = df["Huber损失(聚合)"].astype(float).to_numpy()
#
# # =============================
# # 3) 黑白风格折线图（同一张图两条线）
# # =============================
# plt.figure(figsize=(9.2, 3.8), dpi=220)
#
# # TD误差：黑色实线 + 空心圆点
# plt.plot(
#     x, td,
#     linestyle='--', linewidth=1.6,
#     color = '0.35',
#     label = "TD误差",
#     zorder = 2
# )
#
# # Huber损失：深灰虚线 + 空心方块（便于区分）
# plt.plot(
#     x, hub,
#     linestyle='-', linewidth=1.8,
#     color='0.10',
#     label="Huber损失",
#     zorder=3
# )
#
# # 坐标轴与网格样式
# ax = plt.gca()
# ax.grid(True, linestyle='--', linewidth=0.6, color='0.88')
# for sp in ax.spines.values():
#     sp.set_color('0.25')
#
# # 刻度字体：Times New Roman
# for lab in ax.get_xticklabels() + ax.get_yticklabels():
#     lab.set_fontname("Times New Roman")
#
# plt.xlabel("实例个数", fontname="SimSun", fontsize=12)
# plt.ylabel("数值", fontname="SimSun", fontsize=12)
#
# plt.legend(
#     loc='upper right',
#     frameon=True, framealpha=1,
#     edgecolor='0.25',
#     prop={'family': 'SimSun', 'size': 10}
# )
#
# plt.tight_layout()
#
# # =============================
# # 4) 导出高清图片（推荐SVG + PNG）
# # =============================
# plt.savefig("convergence.svg", bbox_inches="tight", pad_inches=0.02)
#
# plt.show()

# # 多个算法的利润收敛对比（主图+放大图，左右排布）
# import pandas as pd
# import matplotlib as mpl
# import matplotlib.pyplot as plt
# from matplotlib.gridspec import GridSpec
#
# # =============================
# # 字体：英文 Times New Roman + 中文宋体/微软雅黑兜底
# # =============================
# mpl.rcParams['axes.unicode_minus'] = False
# mpl.rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei', 'Arial Unicode MS']
# mpl.rcParams['font.serif'] = ['Times New Roman']
#
# # ✅ 全局字号稍微大一点（你也可以按需再调）
# mpl.rcParams['axes.labelsize'] = 14
# mpl.rcParams['axes.titlesize'] = 16
# mpl.rcParams['legend.fontsize'] = 12
# mpl.rcParams['xtick.labelsize'] = 12
# mpl.rcParams['ytick.labelsize'] = 12
#
# def plot_main_and_zoom_side_by_side(
#     xlsx_path: str,
#     sheet_name=0,
#     x_col="Iteration",     # 或 "迭代次数"
#     cols=("REHH", "HH", "PSO", "GA", "DE"),
#     mark_every=50,
#     out_svg="profit_convergence_side_by_side.svg",
#     out_png="profit_convergence_side_by_side.png",
#     zoom_xlim=(300, 400),
#     zoom_ylim=(2200, 2700),
# ):
#     df = pd.read_excel(xlsx_path, sheet_name=sheet_name)
#
#     if x_col not in df.columns:
#         x_col = df.columns[0]
#
#     x = df[x_col].to_numpy()
#     plot_cols = [c for c in cols if c in df.columns]
#     if not plot_cols:
#         raise ValueError(f"Excel中找不到要绘制的列：{cols}，当前列名为：{list(df.columns)}")
#
#     # 黑白线型+marker映射（靠线型区分，不靠颜色）
#     style_map = {
#         "REHH": dict(ls='-',  mk='o', c='0.10', lw=2.6, ms=5.2),
#         "HH":   dict(ls='--', mk='s', c='0.25', lw=2.4, ms=5.0),
#         "PSO":  dict(ls='-.', mk='^', c='0.45', lw=2.1, ms=4.8),
#         "GA":   dict(ls=':',  mk='D', c='0.65', lw=2.1, ms=4.6),
#         "DE":   dict(ls=(0, (5, 2)), mk='v', c='0.70', lw=2.1, ms=4.8),
#     }
#
#     # =============================
#     # 左右排布：左2/3主图，右1/3放大图
#     # ✅ 让图“高一点”：把 figsize 的 height 增大
#     # =============================
#     fig = plt.figure(figsize=(13.2, 5.2), dpi=240)  # 原来4.2 -> 5.2（更高）
#     gs = GridSpec(nrows=1, ncols=3, figure=fig, width_ratios=[2, 0.10, 1], wspace=0.14)
#
#     ax_main = fig.add_subplot(gs[0, 0])
#     ax_zoom = fig.add_subplot(gs[0, 2])
#
#     # ---------- 主图 ----------
#     for name in plot_cols:
#         y = pd.to_numeric(df[name], errors="coerce").to_numpy()
#         st = style_map.get(name, dict(ls='-', mk='o', c='0.3', lw=2.0, ms=4.8))
#
#         ax_main.plot(
#             x, y,
#             linestyle=st["ls"], linewidth=st["lw"], color=st["c"],
#             marker=st["mk"], markersize=st["ms"],
#             markerfacecolor='white', markeredgecolor=st["c"], markeredgewidth=1.1,
#             markevery=mark_every,
#             label=name,
#             zorder=3
#         )
#
#     ax_main.grid(True, linestyle='--', linewidth=0.7, color='0.88')
#     for sp in ax_main.spines.values():
#         sp.set_color('0.25')
#         sp.set_linewidth(1.0)
#
#     # 刻度字体 Times New Roman（确保数字是 TNR）
#     for lab in ax_main.get_xticklabels() + ax_main.get_yticklabels():
#         lab.set_fontname("Times New Roman")
#
#     ax_main.set_xlabel("迭代次数", fontname="SimSun", fontsize=14)
#     ax_main.set_ylabel("平均利润", fontname="SimSun", fontsize=14)
#
#     ax_main.legend(
#         loc='lower right',
#         frameon=True, framealpha=1,
#         edgecolor='0.25',
#         prop={'family': 'Times New Roman', 'size': 12}
#     )
#
#     # ---------- 放大图（右侧） ----------
#     for name in plot_cols:
#         y = pd.to_numeric(df[name], errors="coerce").to_numpy()
#         st = style_map.get(name, dict(ls='-', mk='o', c='0.3', lw=1.8, ms=4.2))
#
#         ax_zoom.plot(
#             x, y,
#             linestyle=st["ls"], linewidth=max(1.6, st["lw"]-0.5), color=st["c"],
#             marker=st["mk"], markersize=max(4.0, st["ms"]-0.8),
#             markerfacecolor='white', markeredgecolor=st["c"], markeredgewidth=1.0,
#             markevery=mark_every,
#             zorder=3
#         )
#
#     ax_zoom.set_xlim(*zoom_xlim)
#     ax_zoom.set_ylim(*zoom_ylim)
#     ax_zoom.grid(True, linestyle='--', linewidth=0.65, color='0.90')
#     for sp in ax_zoom.spines.values():
#         sp.set_color('0.25')
#         sp.set_linewidth(1.0)
#
#     for lab in ax_zoom.get_xticklabels() + ax_zoom.get_yticklabels():
#         lab.set_fontname("Times New Roman")
#
#     ax_zoom.set_xlabel("迭代次数", fontname="SimSun", fontsize=14)
#     ax_zoom.set_ylabel("平均利润", fontname="SimSun", fontsize=14)
#
#     # 让两张图更紧凑
#     fig.tight_layout()
#
#     # 导出：SVG + 高清PNG
#     fig.savefig(out_svg, bbox_inches="tight", pad_inches=0.02)
#     plt.show()
#
#     print("[OK] saved:", out_svg, out_png)
#
# # ======== 用法：改成你的文件 ========
# xlsx_path = r"G:\LRP\毕业论文实验数据.xlsx"
# plot_main_and_zoom_side_by_side(
#     xlsx_path=xlsx_path,
#     sheet_name="四种算法的30个仓库的2k次迭代利润收敛曲线",
#     x_col="Iteration",
#     cols=("REHH", "HH", "PSO", "GA", "DE"),
#     mark_every=50,
#     zoom_xlim=(300, 400),
#     zoom_ylim=(2200, 2700),
#     out_svg="compare_profit_convergence.svg"
#)



# # =========================================================
#
# # 算子贡献率
# import matplotlib as mpl
# import matplotlib.pyplot as plt
# import numpy as np
#
# # =============================
# # 全局风格设置
# # =============================
# mpl.rcParams['axes.unicode_minus'] = False
# mpl.rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei', 'Arial Unicode MS']
# mpl.rcParams['font.serif'] = ['Times New Roman']
# mpl.rcParams['axes.titlesize'] = 16
# mpl.rcParams['legend.fontsize'] = 14
#
# # =============================
# # 数据
# # =============================
# # 图1：开发类 / 探索类
# labels1 = ['开发类算子', '探索类算子']
# sizes1 = [93.7, 6.3]
#
# # 图2：六个算子
# labels2 = ['GGU', 'ER', 'DD', 'GP', 'SF', 'PA']
# sizes2 = [45.3, 35.7, 12.6, 3.0, 1.4, 2.0]
#
# # =============================
# # 黑白配色 + 纹理
# # =============================
# colors1 = ['0.30', '0.90']
# colors2 = ['0.30', '0.50', '0.70', '0.85', '0.90', '0.97']
#
#
# hatches1 = ['///', '\\\\\\']
# hatches2 = ['///', '\\\\\\', 'xxx', '---', '...', '+++']
#
# # =============================
# # 工具函数
# # =============================
# def pct_fmt(v):
#     return f'{v:.1f}%'
#
# def add_pct_labels_with_leaders(ax, wedges, sizes, text_positions=None, fs=12):
#     """
#     给饼图添加“引导线 + 百分比文字”
#     参数：
#         ax            : 子图对象
#         wedges        : ax.pie返回的扇区对象
#         sizes         : 原始百分比数据
#         text_positions: 手动指定文字位置，格式为 [(x1,y1), (x2,y2), ...]
#                         若为 None，则自动按扇区方向放置
#         fs            : 字号
#     """
#     for i, (wedge, val) in enumerate(zip(wedges, sizes)):
#         # 扇区中间角度（度 -> 弧度）
#         ang = (wedge.theta2 + wedge.theta1) / 2.0
#         ang_rad = np.deg2rad(ang)
#
#         # 引导线起点：饼图边缘
#         x = np.cos(ang_rad)
#         y = np.sin(ang_rad)
#
#         # 文字位置
#         if text_positions is not None:
#             tx, ty = text_positions[i]
#         else:
#             tx = 1.20 * np.cos(ang_rad)
#             ty = 1.20 * np.sin(ang_rad)
#
#         # 左右对齐自动调整
#         ha = 'left' if tx >= 0 else 'right'
#
#         ax.annotate(
#             pct_fmt(val),
#             xy=(x, y),               # 箭头起点：饼块边缘
#             xytext=(tx, ty),         # 文本位置
#             ha=ha, va='center',
#             fontsize=fs,
#             fontname='Times New Roman',
#             arrowprops=dict(
#                 arrowstyle='-',
#                 color='black',
#                 lw=0.9,
#                 shrinkA=0,
#                 shrinkB=0,
#                 connectionstyle='arc3'
#             )
#         )
#
# # =============================
# # 创建画布：左右排版
# # =============================
# fig, axes = plt.subplots(
#     1, 2,
#     figsize=(12.6, 5.6),
#     dpi=300,
#     facecolor='white'
# )
#
# # =========================================================
# # 左图：开发类 / 探索类
# # =========================================================
# wedges1, texts1 = axes[0].pie(
#     sizes1,
#     labels=None,
#     colors=colors1,
#     startangle=90,
#     counterclock=False,
#     wedgeprops=dict(edgecolor='black', linewidth=1.2)
# )
#
# for w, h in zip(wedges1, hatches1):
#     w.set_hatch(h)
#
# # 左图百分比位置（也可以不给，自动放置）
# text_pos1 = [
#     (0.45, -1.08),   # 93.7%
#     (-0.10, 1.32)    # 6.3%
# ]
# add_pct_labels_with_leaders(axes[0], wedges1, sizes1, text_positions=text_pos1, fs=12)
#
# axes[0].legend(
#     wedges1, labels1,
#     loc='lower center',
#     bbox_to_anchor=(0.5, -0.10),
#     ncol=2,
#     frameon=False,
#     prop={'family': 'SimSun', 'size': 12}
# )

# # 算子贡献率曲线
# import pandas as pd
# import matplotlib as mpl
# import matplotlib.pyplot as plt
# import numpy as np
#
# # =============================
# # 全局风格设置
# # =============================
# mpl.rcParams['axes.unicode_minus'] = False
# mpl.rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei', 'Arial Unicode MS']
# mpl.rcParams['font.serif'] = ['Times New Roman']
#
# # 全局字号统一为 14
# mpl.rcParams['font.size'] = 14
# mpl.rcParams['axes.labelsize'] = 14
# mpl.rcParams['axes.titlesize'] = 14
# mpl.rcParams['legend.fontsize'] = 14
# mpl.rcParams['xtick.labelsize'] = 14
# mpl.rcParams['ytick.labelsize'] = 14
#
# # =============================
# # 读取 Excel 数据
# # =============================
# xlsx_path = r"G:\LRP\毕业论文实验数据.xlsx"
# sheet_name = "算子正向收益贡献占比"
#
# df = pd.read_excel(xlsx_path, sheet_name=sheet_name)
#
# # 去掉列名两端空格，防止 Excel 里有隐藏空格
# df.columns = [str(c).strip() for c in df.columns]
#
# # 尝试找到目标列
# col_dev = None
# col_exp = None
#
# for c in df.columns:
#     if str(c).strip() == "MA(10)开发类":
#         col_dev = c
#     if str(c).strip() == "MA(10)探索类":
#         col_exp = c
#
# if col_dev is None or col_exp is None:
#     raise ValueError(
#         f"未找到列 'MA(10)开发类' 或 'MA(10)探索类'。\n当前列名为：{list(df.columns)}"
#     )
#
# # 转成数值，并去除空值
# y_dev = pd.to_numeric(df[col_dev], errors='coerce')
# y_exp = pd.to_numeric(df[col_exp], errors='coerce')
#
# valid_mask = ~(y_dev.isna() | y_exp.isna())
# y_dev = y_dev[valid_mask].to_numpy()
# y_exp = y_exp[valid_mask].to_numpy()
#
# # 横轴：迭代次数
# x = np.arange(1, len(y_dev) + 1)
#
# # =============================
# # 作图
# # =============================
# fig, ax = plt.subplots(figsize=(11.2, 4.2), dpi=300, facecolor='white')
#
# # 黑白风：不用彩色，用不同线型 + 灰度 + marker区分
# ax.plot(
#     x, y_dev,
#     linestyle='-',
#     linewidth=2.0,
#     color='0.20',
#     label='开发类算子',
#     zorder=3
# )
#
# ax.plot(
#     x, y_exp,
#     linestyle='-',
#     linewidth=2.0,
#     color='0.55',
#     label='探索类算子',
#     zorder=3
# )
#
#
# # =============================
# # 坐标轴与网格
# # =============================
# ax.set_xlim(1, len(x))
# ax.set_ylim(0, 1.05)
#
# ax.set_xlabel("迭代次数", fontname='SimSun')
# ax.set_ylabel("收益贡献率", fontname='SimSun')
#
# # y轴数字用 Times New Roman
# for lab in ax.get_yticklabels():
#     lab.set_fontname("Times New Roman")
#
# # x轴数字也用 Times New Roman
# for lab in ax.get_xticklabels():
#     lab.set_fontname("Times New Roman")
#
# # 控制 x 轴刻度密度，避免过密
# xtick_num = 18
# xticks = np.linspace(1, len(x), xtick_num, dtype=int)
# xticks = np.unique(xticks)
# ax.set_xticks(xticks)
#
# # 网格线
# ax.grid(True, axis='y', linestyle='--', linewidth=0.8, color='0.82')
# ax.grid(False, axis='x')
#
# # 边框风格
# for spine in ax.spines.values():
#     spine.set_color('0.25')
#     spine.set_linewidth(0.9)
#
# # 图例
# ax.legend(
#     loc='lower right',
#     frameon=True,
#     framealpha=1,
#     edgecolor='0.25',
#     facecolor='white',
#     prop={'family': 'SimSun', 'size': 12}
# )
#
# # =============================
# # 布局与导出
# # =============================
# plt.tight_layout()
#
# out_svg = 'operator_contribution_curve_ma10.svg'
#
# plt.savefig(out_svg, bbox_inches='tight', pad_inches=0.03)
# plt.show()
#
# print('[OK] saved:', out_svg)

# # 固定成本敏感性
# import matplotlib as mpl
# import matplotlib.pyplot as plt
# import pandas as pd
#
# # =============================
# # 全局风格设置
# # =============================
# mpl.rcParams['axes.unicode_minus'] = False
# mpl.rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei', 'Arial Unicode MS']
# mpl.rcParams['font.serif'] = ['Times New Roman']
#
# mpl.rcParams['font.size'] = 12
# mpl.rcParams['axes.labelsize'] = 12
# mpl.rcParams['axes.titlesize'] = 12
# mpl.rcParams['legend.fontsize'] = 12
# mpl.rcParams['xtick.labelsize'] = 12
# mpl.rcParams['ytick.labelsize'] = 12
#
# # =============================
# # 原始数据
# # =============================
# data = {
#     'c_fix': [25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300, 325, 350, 375, 400],
#     'c_fix_mean_profit': [
#         2775.811181, 2637.100932, 2566.570710, 2515.880857,
#         2479.965061, 2457.633861, 2375.928920, 2389.427662,
#         2346.152001, 2318.753785, 2310.531149, 2307.722135,
#         2285.566747, 2258.709414, 2262.251799, 2175.112253
#     ],
#     'c_fix_mean_open_num': [
#         13.1, 10.8, 7.8, 6.1, 4.8, 4.2, 4.5, 2.9,
#         3.3, 3.1, 2.6, 2.2, 2.1, 2.1, 1.8, 2.3
#     ],
#     'c_fix_mean_avg_open_site_delivery_price': [
#         4.118931269, 4.089647275, 4.028888268, 4.010705552,
#         3.972577297, 3.980617003, 3.999951061, 3.931985683,
#         3.929410834, 3.916032344, 3.895023788, 3.877989672,
#         3.876908582, 3.856874707, 3.894972550, 3.884024873
#     ]
# }
#
# df = pd.DataFrame(data)
#
# x = df['c_fix'].to_numpy()
# y1 = df['c_fix_mean_profit'].to_numpy()
# y2 = df['c_fix_mean_open_num'].to_numpy()
# y3 = df['c_fix_mean_avg_open_site_delivery_price'].to_numpy()
#
# # =============================
# # 创建三联图
# # =============================
# fig, axes = plt.subplots(
#     3, 1,
#     figsize=(9.2, 8.4),
#     dpi=300,
#     sharex=True,
#     facecolor='white'
# )
#
# # 黑白风线型设置
# style1 = dict(color='0.10', lw=2.1, ls='-',  marker='o', ms=4.8, mfc='white', mec='0.10', mew=1.0)
# style2 = dict(color='0.30', lw=2.1, ls='--', marker='s', ms=4.6, mfc='white', mec='0.30', mew=1.0)
# style3 = dict(color='0.45', lw=2.1, ls='-.', marker='^', ms=4.8, mfc='white', mec='0.45', mew=1.0)
#
# # 子图1
# axes[0].plot(x, y1, **style1, zorder=3)
# axes[0].set_ylabel("平均利润", fontname='SimSun')
#
# # 子图2
# axes[1].plot(x, y2, **style2, zorder=3)
# axes[1].set_ylabel("站点平均开启数", fontname='SimSun')
#
# # 子图3
# axes[2].plot(x, y3, **style3, zorder=3)
# axes[2].set_ylabel("已开启站点平均配送费用", fontname='SimSun')
# axes[2].set_xlabel("固定成本", fontname='SimSun')
#
# # 坐标轴、网格、边框
# for ax in axes:
#     ax.grid(True, axis='y', linestyle='--', linewidth=0.75, color='0.85')
#     ax.grid(False, axis='x')
#
#     for spine in ax.spines.values():
#         spine.set_color('0.25')
#         spine.set_linewidth(1.0)
#
#     for lab in ax.get_xticklabels() + ax.get_yticklabels():
#         lab.set_fontname("Times New Roman")
#
# axes[2].set_xticks(x)
#
# axes[0].margins(x=0.02, y=0.10)
# axes[1].margins(x=0.02, y=0.12)
# axes[2].margins(x=0.02, y=0.12)
#
# plt.tight_layout(h_pad=1.25)
#
# out_svg = "c_fix_sensity.svg"
# plt.savefig(out_svg, bbox_inches='tight', pad_inches=0.03, format='svg')
# plt.show()
#
# print(f"[OK] saved: {out_svg}")


# # 单位运输成本的敏感性
# import matplotlib as mpl
# import matplotlib.pyplot as plt
# import pandas as pd
#
# # =============================
# # 全局风格设置
# # =============================
# mpl.rcParams['axes.unicode_minus'] = False
# mpl.rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei', 'Arial Unicode MS']
# mpl.rcParams['font.serif'] = ['Times New Roman']
#
# mpl.rcParams['font.size'] = 12
# mpl.rcParams['axes.labelsize'] = 12
# mpl.rcParams['axes.titlesize'] = 12
# mpl.rcParams['legend.fontsize'] = 12
# mpl.rcParams['xtick.labelsize'] = 12
# mpl.rcParams['ytick.labelsize'] = 12
#
# # =============================
# # 原始数据
# # =============================
# data = {
#     'c_veh': [0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2,
#               0.225, 0.25, 0.275, 0.3, 0.325, 0.35, 0.375, 0.4],
#     'c_veh_mean_profit': [
#         2517.988433, 2508.591436, 2500.783602, 2493.645274,
#         2485.834047, 2479.097099, 2469.098973, 2461.616403,
#         2465.090260, 2462.660836, 2440.872156, 2427.338223,
#         2432.243718, 2416.854502, 2427.108593, 2414.345963
#     ],
#     'c_veh_mean_open_num': [
#         6.1, 5.5, 6.0, 5.9, 5.9, 6.0, 5.9, 5.7,
#         5.7, 4.9, 5.9, 5.8, 5.7, 5.7, 4.7, 5.6
#     ],
#     'c_veh_mean_avg_open_site_delivery_price': [
#         4.014664434, 3.988068016, 4.019459304, 4.035029825,
#         4.019882326, 4.050564625, 4.022283994, 4.055550044,
#         4.056549635, 4.072740094, 4.072056712, 4.059779733,
#         4.090336407, 4.088611843, 4.076459504, 4.119635269
#     ]
# }
#
# df = pd.DataFrame(data)
#
# x = df['c_veh'].to_numpy()
# y1 = df['c_veh_mean_profit'].to_numpy()
# y2 = df['c_veh_mean_open_num'].to_numpy()
# y3 = df['c_veh_mean_avg_open_site_delivery_price'].to_numpy()
#
# # =============================
# # 创建三联图
# # =============================
# fig, axes = plt.subplots(
#     3, 1,
#     figsize=(9.2, 8.4),
#     dpi=300,
#     sharex=True,
#     facecolor='white'
# )
#
# # 黑白风线型设置
# style1 = dict(color='0.10', lw=2.1, ls='-',  marker='o', ms=4.8, mfc='white', mec='0.10', mew=1.0)
# style2 = dict(color='0.30', lw=2.1, ls='--', marker='s', ms=4.6, mfc='white', mec='0.30', mew=1.0)
# style3 = dict(color='0.45', lw=2.1, ls='-.', marker='^', ms=4.8, mfc='white', mec='0.45', mew=1.0)
#
# # =============================
# # 子图1：平均利润
# # =============================
# axes[0].plot(x, y1, **style1, zorder=3)
# axes[0].set_ylabel("平均利润", fontname='SimSun')
#
# # =============================
# # 子图2：站点平均开启数
# # =============================
# axes[1].plot(x, y2, **style2, zorder=3)
# axes[1].set_ylabel("站点平均开启数", fontname='SimSun')
#
# # =============================
# # 子图3：已开启站点平均配送费用
# # =============================
# axes[2].plot(x, y3, **style3, zorder=3)
# axes[2].set_ylabel("已开启站点平均配送费用", fontname='SimSun')
# axes[2].set_xlabel("单位运输成本", fontname='SimSun')
#
# # =============================
# # 坐标轴、网格、边框
# # =============================
# for ax in axes:
#     ax.grid(True, axis='y', linestyle='--', linewidth=0.75, color='0.85')
#     ax.grid(False, axis='x')
#
#     for spine in ax.spines.values():
#         spine.set_color('0.25')
#         spine.set_linewidth(1.0)
#
#     for lab in ax.get_xticklabels() + ax.get_yticklabels():
#         lab.set_fontname("Times New Roman")
#
# # x轴刻度
# axes[2].set_xticks(x)
# axes[2].set_xticklabels([f"{v:g}" for v in x], rotation=0)
#
# # 适当留白，避免线贴边
# axes[0].margins(x=0.02, y=0.10)
# axes[1].margins(x=0.02, y=0.12)
# axes[2].margins(x=0.02, y=0.12)
#
# # =============================
# # 布局与导出
# # =============================
# plt.tight_layout(h_pad=1.25)
#
# out_svg = "c_veh_sensity.svg"
#
# plt.savefig(out_svg, bbox_inches='tight', pad_inches=0.03)
# plt.show()
#
# print("[OK] saved:", out_svg)


# # 无人机行驶速度敏感性
# import matplotlib as mpl
# import matplotlib.pyplot as plt
# import pandas as pd
#
# # =============================
# # 全局风格设置
# # =============================
# mpl.rcParams['axes.unicode_minus'] = False
# mpl.rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei', 'Arial Unicode MS']
# mpl.rcParams['font.serif'] = ['Times New Roman']
#
# mpl.rcParams['font.size'] = 12
# mpl.rcParams['axes.labelsize'] = 12
# mpl.rcParams['axes.titlesize'] = 12
# mpl.rcParams['legend.fontsize'] = 12
# mpl.rcParams['xtick.labelsize'] = 12
# mpl.rcParams['ytick.labelsize'] = 12
#
# # =============================
# # 原始数据
# # =============================
# data = {
#     'veh_speed': [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75,
#                   0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15],
#     'veh_speed_mean_profit': [
#         2188.621799, 2198.85863, 2242.65988, 2281.980523,
#         2308.47544, 2358.057439, 2369.47876, 2394.19208,
#         2412.57533, 2450.423193, 2474.443653, 2481.486397,
#         2515.880857, 2546.021967, 2548.539413, 2583.266179
#     ],
#     'veh_speed_mean_open_num': [
#         2.1, 3.2, 3.2, 3.7,
#         4.3, 3.9, 4.5, 5.4,
#         6.0, 5.8, 5.9, 6.1,
#         6.1, 6.0, 6.6, 6.4
#     ],
#     'veh_speed_mean_avg_open_site_delivery_price': [
#         3.643649205, 3.647261617, 3.643044075, 3.72605698,
#         3.759310303, 3.774967623, 3.835448696, 3.855209775,
#         3.910934092, 3.942199517, 3.967534725, 3.952882202,
#         4.010705552, 4.038929051, 4.05517248, 4.073153214
#     ],
#     'veh_speed_mean_cpu_time': [
#         137.9012214, 137.85856, 138.6531349, 142.9981061,
#         138.1539959, 137.9103015, 138.4021585, 138.9597919,
#         138.9829084, 138.3781564, 138.7356658, 139.3465828,
#         138.3488511, 136.2239687, 132.8153513, 132.8149791
#     ]
# }
#
# df = pd.DataFrame(data)
#
# x = df['veh_speed'].to_numpy()
# y1 = df['veh_speed_mean_profit'].to_numpy()
# y2 = df['veh_speed_mean_open_num'].to_numpy()
# y3 = df['veh_speed_mean_avg_open_site_delivery_price'].to_numpy()
#
# # =============================
# # 创建三联图
# # =============================
# fig, axes = plt.subplots(
#     3, 1,
#     figsize=(9.2, 8.4),
#     dpi=300,
#     sharex=True,
#     facecolor='white'
# )
#
# # 黑白风线型设置
# style1 = dict(color='0.10', lw=2.1, ls='-',  marker='o', ms=4.8, mfc='white', mec='0.10', mew=1.0)
# style2 = dict(color='0.30', lw=2.1, ls='--', marker='s', ms=4.6, mfc='white', mec='0.30', mew=1.0)
# style3 = dict(color='0.45', lw=2.1, ls='-.', marker='^', ms=4.8, mfc='white', mec='0.45', mew=1.0)
#
# # =============================
# # 子图1：平均利润
# # =============================
# axes[0].plot(x, y1, **style1, zorder=3)
# axes[0].set_ylabel("平均利润", fontname='SimSun')
#
# # =============================
# # 子图2：站点平均开启数
# # =============================
# axes[1].plot(x, y2, **style2, zorder=3)
# axes[1].set_ylabel("站点平均开启数", fontname='SimSun')
#
# # =============================
# # 子图3：已开启站点平均配送费用
# # =============================
# axes[2].plot(x, y3, **style3, zorder=3)
# axes[2].set_ylabel("已开启站点平均配送费用", fontname='SimSun')
# axes[2].set_xlabel("无人机行驶速度", fontname='SimSun')
#
# # =============================
# # 坐标轴、网格、边框
# # =============================
# for ax in axes:
#     ax.grid(True, axis='y', linestyle='--', linewidth=0.75, color='0.85')
#     ax.grid(False, axis='x')
#
#     for spine in ax.spines.values():
#         spine.set_color('0.25')
#         spine.set_linewidth(1.0)
#
#     for lab in ax.get_xticklabels() + ax.get_yticklabels():
#         lab.set_fontname("Times New Roman")
#
# # x轴刻度
# axes[2].set_xticks(x)
# axes[2].set_xticklabels([f"{v:g}" for v in x], rotation=0)
#
# # 适当留白，避免线贴边
# axes[0].margins(x=0.02, y=0.10)
# axes[1].margins(x=0.02, y=0.12)
# axes[2].margins(x=0.02, y=0.12)
#
# # =============================
# # 布局与导出
# # =============================
# plt.tight_layout(h_pad=1.25)
#
# out_svg = "veh_speed_sensity.svg"
#
# plt.savefig(out_svg, bbox_inches='tight', pad_inches=0.03)
# plt.show()
#
# print("[OK] saved:", out_svg)
#
# # 决策关联分析（黑白论文风格美化版）
# # 修改要求：
# # 1) 距离范围固定为 0~1.4，间隔 0.2
# # 2) 需求范围固定为 200~800，间隔 100
# # 3) 所有字体字号为 14
# # 4) 输出两张 svg 图到根目录下（当前工作目录）
#
# import os
# import numpy as np
# import pandas as pd
# import matplotlib as mpl
# import matplotlib.pyplot as plt
#
# # =========================================================
# # 0. 全局绘图参数
# # =========================================================
# mpl.rcParams['axes.unicode_minus'] = False
# mpl.rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei', 'Arial Unicode MS']
# mpl.rcParams['font.serif'] = ['Times New Roman']
#
# mpl.rcParams['font.size'] = 14
# mpl.rcParams['axes.labelsize'] = 14
# mpl.rcParams['axes.titlesize'] = 14
# mpl.rcParams['legend.fontsize'] = 14
# mpl.rcParams['xtick.labelsize'] = 14
# mpl.rcParams['ytick.labelsize'] = 14
#
# # =========================================================
# # 1. 读取数据
# # =========================================================
# file_path = r"G:\LRP\毕业论文实验数据.xlsx"
# sheet_name = "决策关联分析"
#
# df = pd.read_excel(file_path, sheet_name=sheet_name)
# df.columns = [str(c).strip() for c in df.columns]
#
# col_case = "算例编号"
# col_site = "前置仓编号"
# col_dist = "前置仓到郊区大仓距离"
# col_price = "配送费用"
# col_demand = "需求期望"
# col_open = "是否开启无人机配送服务"
#
# df = df[[col_case, col_site, col_dist, col_price, col_demand, col_open]].copy()
# df = df.dropna(subset=[col_dist, col_price, col_demand, col_open])
#
# for c in [col_dist, col_price, col_demand, col_open]:
#     df[c] = pd.to_numeric(df[c], errors="coerce")
# df = df.dropna(subset=[col_dist, col_price, col_demand, col_open])
#
# print("总数据条数：", len(df))
# print(df.head())
#
# # =========================================================
# # 2. 输出目录：根目录（当前工作目录）
# # =========================================================
# out_dir = "."
# os.makedirs(out_dir, exist_ok=True)
#
# # =========================================================
# # 3. 固定分箱设置
# # =========================================================
# # 距离：0~1.4，间隔0.2
# dist_edges = np.arange(0.0, 1.4 + 0.2, 0.2)  # [0.0, 0.2, ..., 1.4]
# dist_labels = [f"{dist_edges[i]:.1f}~{dist_edges[i+1]:.1f}" for i in range(len(dist_edges) - 1)]
#
# # 需求：200~800，间隔100
# demand_edges = np.arange(200, 800 + 100, 100)  # [200, 300, ..., 800]
# demand_labels = [f"{int(demand_edges[i])}~{int(demand_edges[i+1])}" for i in range(len(demand_edges) - 1)]
#
# # =========================================================
# # 4. 工具函数：统一美化坐标轴
# # =========================================================
# def beautify_axis(ax):
#     ax.grid(axis="y", linestyle="--", linewidth=0.8, color="0.85")
#     for spine in ax.spines.values():
#         spine.set_color("0.25")
#         spine.set_linewidth(1.0)
#
#     for lab in ax.get_xticklabels() + ax.get_yticklabels():
#         lab.set_fontname("Times New Roman")
#         lab.set_fontsize(14)
#
# # =========================================================
# # 5. 分析点1：仅基于“已开启前置仓”
# #    距离区间 -> 平均配送费用（柱状图）
# # =========================================================
# def analyze_distance_vs_price_open_only(data, dist_col, price_col, open_col):
#     df1 = data[data[open_col] == 1].copy()
#     print("\n分析点1中已开启样本数：", len(df1))
#
#     if len(df1) == 0:
#         raise ValueError("没有已开启前置仓样本，无法进行分析点1。")
#
#     # 固定距离分箱；范围外的数据自动变成 NaN，不参与统计
#     df1["距离区间"] = pd.cut(
#         df1[dist_col],
#         bins=dist_edges,
#         labels=dist_labels,
#         include_lowest=True,
#         right=True
#     )
#
#     stat_price = (
#         df1.groupby("距离区间", observed=False)
#         .agg(
#             平均配送费用=(price_col, "mean"),
#             样本数=(price_col, "size")
#         )
#         .reindex(dist_labels)
#         .reset_index()
#     )
#
#     fig, ax = plt.subplots(figsize=(10.4, 5.8), dpi=300, facecolor="white")
#
#     bars = ax.bar(
#         stat_price["距离区间"],
#         stat_price["平均配送费用"],
#         width=0.70,
#         color="white",
#         edgecolor="black",
#         linewidth=1.1,
#         hatch="///",
#         zorder=3
#     )
#
#     y_vals = stat_price["平均配送费用"].values
#     y_nonan = y_vals[~pd.isna(y_vals)]
#
#     if len(y_nonan) > 0:
#         y_min = np.min(y_nonan)
#         y_max = np.max(y_nonan)
#         span = y_max - y_min if y_max > y_min else 0.05
#         offset = span * 0.04
#
#         for bar, val in zip(bars, stat_price["平均配送费用"]):
#             if pd.notna(val):
#                 ax.text(
#                     bar.get_x() + bar.get_width() / 2,
#                     bar.get_height() + offset,
#                     f"{val:.3f}",
#                     ha="center",
#                     va="bottom",
#                     fontsize=14,
#                     fontname="Times New Roman"
#                 )
#
#         ax.set_ylim(max(0, y_min - 0.08 * span), y_max + 0.22 * span)
#     else:
#         ax.set_ylim(0, 1)
#
#     ax.set_xlabel("前置仓到郊区大仓距离区间", fontname="SimSun", fontsize=14)
#     ax.set_ylabel("平均配送费用", fontname="SimSun", fontsize=14)
#
#     plt.setp(ax.get_xticklabels(), rotation=18, ha="right")
#     beautify_axis(ax)
#
#     plt.tight_layout()
#
#     fig_path = os.path.join(out_dir, "分析点1_仅已开启前置仓_距离区间平均配送费用柱状图.svg")
#     plt.savefig(fig_path, format="svg", bbox_inches="tight", pad_inches=0.03)
#     plt.show()
#     plt.close()
#
#     return stat_price
#
# stat_price = analyze_distance_vs_price_open_only(
#     df, col_dist, col_price, col_open
# )
# print("\n=== 分析点1统计表（仅已开启前置仓） ===")
# print(stat_price)
#
# # =========================================================
# # 6. 分析点2：距离 × 需求期望 -> 开仓率（热力图）
# # =========================================================
# def analyze_distance_demand_vs_openrate(data, dist_col, demand_col, open_col):
#     df2 = data.copy()
#
#     # 固定距离分箱
#     df2["距离区间"] = pd.cut(
#         df2[dist_col],
#         bins=dist_edges,
#         labels=dist_labels,
#         include_lowest=True,
#         right=True
#     )
#
#     # 固定需求分箱
#     df2["需求区间"] = pd.cut(
#         df2[demand_col],
#         bins=demand_edges,
#         labels=demand_labels,
#         include_lowest=True,
#         right=True
#     )
#
#     heat_open = pd.pivot_table(
#         df2,
#         index="需求区间",
#         columns="距离区间",
#         values=open_col,
#         aggfunc="mean"
#     )
#
#     heat_count = pd.pivot_table(
#         df2,
#         index="需求区间",
#         columns="距离区间",
#         values=open_col,
#         aggfunc="size"
#     )
#
#     # 按预设顺序重排
#     heat_open = heat_open.reindex(index=demand_labels, columns=dist_labels)
#     heat_count = heat_count.reindex(index=demand_labels, columns=dist_labels)
#
#     xlabels = list(heat_open.columns)
#     ylabels = list(heat_open.index)
#     mat = heat_open.values
#
#     fig, ax = plt.subplots(figsize=(9.4, 7.2), dpi=300, facecolor="white")
#
#     im = ax.imshow(
#         mat,
#         aspect="auto",
#         origin="lower",
#         cmap="Greys",
#         vmin=0,
#         vmax=1
#     )
#
#     ax.set_xticks(np.arange(len(xlabels)))
#     ax.set_xticklabels(xlabels, rotation=20, ha="right")
#     ax.set_yticks(np.arange(len(ylabels)))
#     ax.set_yticklabels(ylabels)
#
#     ax.set_xlabel("前置仓到郊区大仓距离区间", fontname="SimSun", fontsize=14)
#     ax.set_ylabel("需求期望区间", fontname="SimSun", fontsize=14)
#
#     # 单元格边界线
#     ax.set_xticks(np.arange(-0.5, len(xlabels), 1), minor=True)
#     ax.set_yticks(np.arange(-0.5, len(ylabels), 1), minor=True)
#     ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
#     ax.tick_params(which="minor", bottom=False, left=False)
#
#     # 数值标注
#     for i in range(mat.shape[0]):
#         for j in range(mat.shape[1]):
#             val = mat[i, j]
#             if pd.notna(val):
#                 txt_color = "white" if val >= 0.55 else "black"
#                 ax.text(
#                     j, i,
#                     f"{val:.2f}",
#                     ha="center",
#                     va="center",
#                     color=txt_color,
#                     fontsize=12,
#                     fontname="Times New Roman"
#                 )
#
#     cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
#     cbar.set_label("无人机配送服务开启率", fontname="SimSun", fontsize=14)
#     cbar.outline.set_edgecolor("0.25")
#     cbar.outline.set_linewidth(1.0)
#     for lab in cbar.ax.get_yticklabels():
#         lab.set_fontname("Times New Roman")
#         lab.set_fontsize(14)
#
#     for spine in ax.spines.values():
#         spine.set_color("0.25")
#         spine.set_linewidth(1.0)
#
#     for lab in ax.get_xticklabels() + ax.get_yticklabels():
#         lab.set_fontname("Times New Roman")
#         lab.set_fontsize(14)
#
#     plt.tight_layout()
#
#     fig_path = os.path.join(out_dir, "分析点2_距离需求期望开仓率热力图.svg")
#     plt.savefig(fig_path, format="svg", bbox_inches="tight", pad_inches=0.03)
#     plt.show()
#     plt.close()
#
#     return heat_open, heat_count
#
# heat_open, heat_count = analyze_distance_demand_vs_openrate(
#     df, col_dist, col_demand, col_open
# )
#
# print("\n=== 分析点2：开仓率热力表 ===")
# print(heat_open)
#
# print("\n=== 分析点2：样本数热力表 ===")
# print(heat_count)
#
# print("\n结果已保存到：")
# print(os.path.abspath("分析点1_仅已开启前置仓_距离区间平均配送费用柱状图.svg"))
# print(os.path.abspath("分析点2_距离需求期望开仓率热力图.svg"))

# 三行两列运营成本（包括固定成本和运输成本）
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# =============================
# 全局风格设置（保持不变）
# =============================
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei', 'Arial Unicode MS']
mpl.rcParams['font.serif'] = ['Times New Roman']

mpl.rcParams['font.size'] = 12
mpl.rcParams['axes.labelsize'] = 12
mpl.rcParams['axes.titlesize'] = 12
mpl.rcParams['legend.fontsize'] = 12
mpl.rcParams['xtick.labelsize'] = 12
mpl.rcParams['ytick.labelsize'] = 12

# =============================
# 固定成本敏感性数据
# =============================
data_fix = {
    'c_fix': [25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300, 325, 350, 375, 400],
    'mean_profit': [
        2775.811181, 2637.100932, 2566.570710, 2515.880857,
        2479.965061, 2457.633861, 2375.928920, 2389.427662,
        2346.152001, 2318.753785, 2310.531149, 2307.722135,
        2285.566747, 2258.709414, 2262.251799, 2175.112253
    ],
    'mean_open_num': [
        13.1, 10.8, 7.8, 6.1, 4.8, 4.2, 4.5, 2.9,
        3.3, 3.1, 2.6, 2.2, 2.1, 2.1, 1.8, 2.3
    ],
    'mean_avg_open_site_delivery_price': [
        4.118931269, 4.089647275, 4.028888268, 4.010705552,
        3.972577297, 3.980617003, 3.999951061, 3.931985683,
        3.929410834, 3.916032344, 3.895023788, 3.877989672,
        3.876908582, 3.856874707, 3.894972550, 3.884024873
    ]
}
df_fix = pd.DataFrame(data_fix)

# =============================
# 单位运输成本敏感性数据
# =============================
data_veh = {
    'c_veh': [0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2,
              0.225, 0.25, 0.275, 0.3, 0.325, 0.35, 0.375, 0.4],
    'mean_profit': [
        2517.988433, 2508.591436, 2500.783602, 2493.645274,
        2485.834047, 2479.097099, 2469.098973, 2461.616403,
        2465.090260, 2462.660836, 2440.872156, 2427.338223,
        2432.243718, 2416.854502, 2427.108593, 2414.345963
    ],
    'mean_open_num': [
        6.1, 5.5, 6.0, 5.9, 5.9, 6.0, 5.9, 5.7,
        5.7, 4.9, 5.9, 5.8, 5.7, 5.7, 4.7, 5.6
    ],
    'mean_avg_open_site_delivery_price': [
        4.014664434, 3.988068016, 4.019459304, 4.035029825,
        4.019882326, 4.050564625, 4.022283994, 4.055550044,
        4.056549635, 4.072740094, 4.072056712, 4.059779733,
        4.090336407, 4.088611843, 4.076459504, 4.119635269
    ]
}
df_veh = pd.DataFrame(data_veh)

# =============================
# 黑白风线型设置
# =============================
style1 = dict(color='0.10', lw=2.1, ls='-',  marker='o', ms=4.8, mfc='white', mec='0.10', mew=1.0)
style2 = dict(color='0.30', lw=2.1, ls='--', marker='s', ms=4.6, mfc='white', mec='0.30', mew=1.0)
style3 = dict(color='0.45', lw=2.1, ls='-.', marker='^', ms=4.8, mfc='white', mec='0.45', mew=1.0)

# =============================
# 创建 3x2 子图
# =============================
fig, axes = plt.subplots(
    3, 2,
    figsize=(9.2, 8.4),
    dpi=300,
    sharex='col',
    facecolor='white'
)

# =============================
# 左列：固定成本敏感性
# =============================
x_fix = df_fix['c_fix'].to_numpy()
y_fix_1 = df_fix['mean_profit'].to_numpy()
y_fix_2 = df_fix['mean_open_num'].to_numpy()
y_fix_3 = df_fix['mean_avg_open_site_delivery_price'].to_numpy()

axes[0, 0].plot(x_fix, y_fix_1, **style1, zorder=3)
axes[0, 0].set_ylabel("平均利润", fontname='SimSun')

axes[1, 0].plot(x_fix, y_fix_2, **style2, zorder=3)
axes[1, 0].set_ylabel("站点平均开启数", fontname='SimSun')

axes[2, 0].plot(x_fix, y_fix_3, **style3, zorder=3)
axes[2, 0].set_ylabel("已开启站点平均配送费用", fontname='SimSun')
axes[2, 0].set_xlabel("固定成本", fontname='SimSun')

# =============================
# 右列：单位运输成本敏感性
# 右侧不再重复写 y 轴标签
# =============================
x_veh = df_veh['c_veh'].to_numpy()
y_veh_1 = df_veh['mean_profit'].to_numpy()
y_veh_2 = df_veh['mean_open_num'].to_numpy()
y_veh_3 = df_veh['mean_avg_open_site_delivery_price'].to_numpy()

axes[0, 1].plot(x_veh, y_veh_1, **style1, zorder=3)
axes[0, 1].set_ylabel("")

axes[1, 1].plot(x_veh, y_veh_2, **style2, zorder=3)
axes[1, 1].set_ylabel("")

axes[2, 1].plot(x_veh, y_veh_3, **style3, zorder=3)
axes[2, 1].set_ylabel("")
axes[2, 1].set_xlabel("单位运输成本", fontname='SimSun')

# =============================
# 坐标轴、网格、边框、字体
# =============================
for ax in axes.ravel():
    ax.grid(True, axis='y', linestyle='--', linewidth=0.75, color='0.75')
    ax.grid(False, axis='x')

    for spine in ax.spines.values():
        spine.set_color('0.25')
        spine.set_linewidth(1.0)

    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontname("Times New Roman")

# =============================
# 抽稀底部横轴刻度，避免重叠
# =============================
fix_tick_idx = np.arange(0, len(x_fix), 2)   # 每隔2个取一个
veh_tick_idx = np.arange(0, len(x_veh), 2)   # 每隔2个取一个

axes[2, 0].set_xticks(x_fix[fix_tick_idx])
axes[2, 0].set_xticklabels([f"{int(v)}" for v in x_fix[fix_tick_idx]], rotation=0)

axes[2, 1].set_xticks(x_veh[veh_tick_idx])
axes[2, 1].set_xticklabels([f"{v:g}" for v in x_veh[veh_tick_idx]], rotation=0)

# 如果你还觉得右下角有点挤，把上面 rotation=0 改成 rotation=30 即可

# =============================
# 留白
# =============================
axes[0, 0].margins(x=0.02, y=0.10)
axes[1, 0].margins(x=0.02, y=0.12)
axes[2, 0].margins(x=0.02, y=0.12)

axes[0, 1].margins(x=0.02, y=0.10)
axes[1, 1].margins(x=0.02, y=0.12)
axes[2, 1].margins(x=0.02, y=0.12)

# =============================
# 布局
# =============================
plt.tight_layout(h_pad=1.25, w_pad=1.0)

# 导出
out_svg = "combined_operation_cost_sensitivity.svg"
plt.savefig(out_svg, bbox_inches='tight', pad_inches=0.03, format='svg')
plt.show()

print(f"[OK] saved: {out_svg}")