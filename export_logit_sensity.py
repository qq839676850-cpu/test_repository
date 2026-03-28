import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# =============================
# 全局风格设置
# =============================
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei', 'Arial Unicode MS']
mpl.rcParams['font.serif'] = ['Times New Roman']

mpl.rcParams['font.size'] = 16
mpl.rcParams['axes.labelsize'] = 16
mpl.rcParams['axes.titlesize'] = 16
mpl.rcParams['legend.fontsize'] = 16
mpl.rcParams['xtick.labelsize'] = 16
mpl.rcParams['ytick.labelsize'] = 16

# =============================
# 原始数据
# =============================
data = {
    'coef_time_sqrt': [
        -2.25, -2.25, -2.25, -2.25, -2.25,
        -1.75, -1.75, -1.75, -1.75, -1.75,
        -1.25, -1.25, -1.25, -1.25, -1.25,
        -0.75, -0.75, -0.75, -0.75, -0.75,
        -0.25, -0.25, -0.25, -0.25, -0.25
    ],
    'coef_delivery_price': [
        -3, -2.5, -2, -1.5, -1,
        -3, -2.5, -2, -1.5, -1,
        -3, -2.5, -2, -1.5, -1,
        -3, -2.5, -2, -1.5, -1,
        -3, -2.5, -2, -1.5, -1
    ],
    'mean_profit': [
        3251.778888, 3159.436871, 3118.912529, 3167.582938, 3496.439535,
        3162.713432, 3040.851127, 2933.249376, 2878.175124, 3031.924631,
        3102.173175, 2945.436567, 2784.509209, 2648.943119, 2645.480525,
        3108.885107, 2913.659412, 2694.760849, 2480.792984, 2339.218449,
        3190.490035, 2970.646682, 2728.972776, 2462.589015, 2214.146334
    ],
    'mean_open_num': [
        5, 5.1, 5.6, 6.3, 7.5,
        4.3, 4.7, 4.6, 5.1, 6.4,
        3.5, 3.3, 3.9, 4.0, 4.7,
        2.3, 2.1, 2.3, 2.6, 2.9,
        1.0, 1.0, 1.0, 1.0, 1.2
    ],
    'mean_avg_open_site_delivery_price': [
        4.30302155, 4.39747588, 4.766772742, 5.463323151, 6.961467958,
        4.10678728, 4.227297362, 4.426094855, 4.92778238, 6.075645016,
        3.88263789, 3.949345026, 4.083606426, 4.461997062, 5.334152608,
        3.74442624, 3.731267823, 3.8405415, 4.04960775, 4.767108302,
        3.671646393, 3.63321193, 3.64580418, 3.78610701, 4.342609888
    ]
}

df = pd.DataFrame(data)

# =============================
# 透视成热力图矩阵
# 行：coef_time_sqrt
# 列：coef_delivery_price
# =============================
row_order = sorted(df['coef_time_sqrt'].unique())
col_order = sorted(df['coef_delivery_price'].unique())

heat_profit = df.pivot(index='coef_time_sqrt', columns='coef_delivery_price', values='mean_profit').reindex(index=row_order, columns=col_order)
heat_open   = df.pivot(index='coef_time_sqrt', columns='coef_delivery_price', values='mean_open_num').reindex(index=row_order, columns=col_order)
heat_price  = df.pivot(index='coef_time_sqrt', columns='coef_delivery_price', values='mean_avg_open_site_delivery_price').reindex(index=row_order, columns=col_order)

mats = [heat_profit.values, heat_open.values, heat_price.values]
ylabels = [f"{v:g}" for v in row_order]
xlabels = [f"{v:g}" for v in col_order]

# =============================
# 作图：三个横向子图
# =============================
fig, axes = plt.subplots(
    1, 3,
    figsize=(15.6, 4.9),
    dpi=300,
    facecolor='white'
)

titles = ['平均利润', '站点平均开启数', '已开启站点平均配送费用']

for ax, mat, title in zip(axes, mats, titles):
    im = ax.imshow(
        mat,
        aspect='auto',
        origin='lower',
        cmap='Greys'
    )

    ax.set_xticks(np.arange(len(xlabels)))
    ax.set_xticklabels(xlabels)
    ax.set_yticks(np.arange(len(ylabels)))
    ax.set_yticklabels(ylabels)

    ax.set_xlabel("‘配送费用’系数", fontname='SimSun')
    ax.set_ylabel("‘配送时效_开方’系数", fontname='SimSun')
    ax.set_title(title, fontname='SimSun', pad=8)

    # 单元格边界线
    ax.set_xticks(np.arange(-0.5, len(xlabels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ylabels), 1), minor=True)
    ax.grid(which='minor', color='white', linestyle='-', linewidth=1.1)
    ax.tick_params(which='minor', bottom=False, left=False)

    # 边框
    for spine in ax.spines.values():
        spine.set_color('0.25')
        spine.set_linewidth(1.0)

    # 刻度字体
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontname("Times New Roman")

    # 数值标注
    vmin = np.nanmin(mat)
    vmax = np.nanmax(mat)
    mid = (vmin + vmax) / 2

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if pd.notna(val):
                txt_color = 'white' if val > mid else 'black'
                if title == '平均利润':
                    txt = f"{val:.0f}"
                elif title == '站点平均开启数':
                    txt = f"{val:.1f}".rstrip('0').rstrip('.')
                else:
                    txt = f"{val:.2f}"
                ax.text(
                    j, i, txt,
                    ha='center', va='center',
                    color=txt_color,
                    fontsize=16,
                    fontname='Times New Roman'
                )

    # colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.outline.set_edgecolor('0.25')
    cbar.outline.set_linewidth(1.0)
    for lab in cbar.ax.get_yticklabels():
        lab.set_fontname("Times New Roman")
        lab.set_fontsize(16)

plt.tight_layout(w_pad=1.2)

out_svg = "logit_sensity_heatmaps.svg"

plt.savefig(out_svg, bbox_inches='tight', pad_inches=0.03)
plt.show()

print("[OK] saved:", out_svg)