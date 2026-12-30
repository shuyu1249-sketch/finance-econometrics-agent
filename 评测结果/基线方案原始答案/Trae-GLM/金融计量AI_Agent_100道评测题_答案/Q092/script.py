# -*- coding: utf-8 -*-
"""Q092 收益率曲线变动的主成分分析
对国债收益率曲线8期限日度变动（基点）的协方差矩阵做 PCA（np.linalg.eigh）。
"""
import pandas as pd
import numpy as np

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
F = ROOT + r"\02_题目数据\Q092_收益率曲线变动的主成分分析\Q092_国债收益率曲线全期限.csv"

try:
    df = pd.read_csv(F, encoding="utf-8-sig")
except UnicodeDecodeError:
    df = pd.read_csv(F, encoding="gbk")
df["日期"] = pd.to_datetime(df["日期"])
df = df.sort_values("日期").reset_index(drop=True)

cols = ["收益率_3月", "收益率_6月", "收益率_1年", "收益率_3年",
        "收益率_5年", "收益率_7年", "收益率_10年", "收益率_30年"]
tenors = ["3月", "6月", "1年", "3年", "5年", "7年", "10年", "30年"]

dX = df[cols].diff().dropna() * 100.0  # 日度变动，基点（1bp = 0.01%）
X = dX.values
C = np.cov(X, rowvar=False, ddof=1)  # 8x8 协方差矩阵

w, V = np.linalg.eigh(C)  # 升序特征值
idx = np.argsort(w)[::-1]
w = w[idx]
V = V[:, idx]

total_var = w.sum()
share = w / total_var
cum = np.cumsum(share)

# 特征向量符号规范化：使每列载荷绝对值和最大分量为正，便于解释
for j in range(V.shape[1]):
    if V[np.argmax(np.abs(V[:, j])), j] < 0:
        V[:, j] = -V[:, j]

pc1 = V[:, 0]
pc2 = V[:, 1]
pc3 = V[:, 2]
std_pc1 = np.sqrt(w[0])

lines = []
lines.append(f"样本区间：{df['日期'].min().date()} 至 {df['日期'].max().date()}，日度变动观测数：{len(dX)}（基点口径，1bp=0.01%）")
lines.append("方法：对8期限日度变动（基点）的协方差矩阵做特征分解 PCA（np.linalg.eigh，样本协方差 ddof=1）")
lines.append(f"第一主成分（PC1）方差贡献率：{share[0]:.4f}（{share[0]*100:.2f}%）")
lines.append(f"第二主成分（PC2）方差贡献率：{share[1]:.4f}（{share[1]*100:.2f}%）")
lines.append(f"第三主成分（PC3）方差贡献率：{share[2]:.4f}（{share[2]*100:.2f}%）")
lines.append(f"前三个主成分累计方差贡献率：{cum[2]:.4f}（{cum[2]*100:.2f}%）")
for t, v in zip(tenors, pc1):
    lines.append(f"PC1载荷 收益率_{t}：{v:+.4f}")
for t, v in zip(tenors, pc2):
    lines.append(f"PC2载荷 收益率_{t}：{v:+.4f}")
for t, v in zip(tenors, pc3):
    lines.append(f"PC3载荷 收益率_{t}：{v:+.4f}")
lines.append(f"PC1载荷特征：8个期限载荷全为正、同号（最小 {pc1.min():.4f}，最大 {pc1.max():.4f}），即各期限同向变动，为水平因子；载荷自短端向长端递减（3月 {pc1[0]:+.4f} → 30年 {pc1[-1]:+.4f}），短端弹性约为长端2倍，反映短端波动更大；PC1每变动1个标准差对应各期限平均变动约 {std_pc1*pc1.mean():.2f}bp（3月约{std_pc1*pc1[0]:.2f}bp、30年约{std_pc1*pc1[-1]:.2f}bp）的近似平行移动")
lines.append(f"PC2载荷特征：短端与长端符号相反（3月载荷 {pc2[0]:+.4f}，1年 {pc2[2]:+.4f}附近过零，30年载荷 {pc2[-1]:+.4f}），短端正、长端负，对应期限利差（长短期差）反向变动，为斜率因子：正冲击使短端相对长端抬升（曲线变平），负冲击使曲线变陡")
lines.append(f"PC3载荷特征：两端（3月 {pc3[0]:+.4f}、5年及以上约 {pc3[4]:+.3f}~{pc3[7]:+.3f}）为负、6月-1年段（{pc3[1]:+.4f}、{pc3[2]:+.4f}）为正，呈“中短端相对两端隆起/凹陷”的弯曲形态，为曲率因子，对应收益率曲线弯曲程度（凸性）变化")
lines.append("水平（PC1）经济含义：市场利率整体升降，主要由货币政策（资金面、政策利率预期）与宏观基本面（通胀、增长预期）驱动，解释了曲线变动的绝大部分")
lines.append("斜率（PC2）经济含义：长短期利差变化，反映货币政策周期（加息/降息预期）对短端与长端的不同影响，如紧缩抬短端、衰退预期压长端时曲线趋平")
lines.append("曲率（PC3）经济含义：曲线弯曲度变化，常与期限偏好、骑乘/凸性交易及中期供需冲击有关，如中期券抛售使曲线中段相对两端抬升")
lines.append(f"结论：前三个主成分累计解释 {cum[2]*100:.2f}% 的曲线变动，其中水平因子单独解释 {share[0]*100:.2f}%，符合利率曲线“水平-斜率-曲率”三因子经典结构，可用三因子近似刻画国债收益率曲线全部动态")

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q092\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
