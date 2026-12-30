# -*- coding: utf-8 -*-
"""
Q004 行业股票平均收益率的独立样本t检验
口径：行业分组映射表 Q004 分组字段；科技 = 电子+计算机+通信+电力设备，公用事业 = 公用事业。
观测单位：股票。每只股票先求 2015—2025 年平均月收益率（每股 ≥24 个有效月，不足剔除），
再对两组个股均值做等方差（Student）双侧 t 检验，显著性水平 5%。
输出：两组比较结果表（CSV/Excel）、两组分布图、答案数值
"""
import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

D03 = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\01_共享数据\D03_上市公司月度面板.csv"
MAP = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q004_行业股票平均收益率的独立样本t检验\行业分组映射.csv"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q004"
os.makedirs(OUT, exist_ok=True)

# ---------- 读取（大文件只读需要的列） ----------
df = pd.read_csv(D03, usecols=["股票代码", "行业名称", "月份", "月收益率"],
                 dtype={"股票代码": str}, encoding="utf-8-sig")
mp = pd.read_csv(MAP, encoding="utf-8-sig")
mp = mp[mp["Q004是否入样"] == "是"][["行业名称", "Q004分组"]]
print("入样行业映射：", dict(zip(mp["行业名称"], mp["Q004分组"])))

df = df.merge(mp, on="行业名称", how="inner")   # 只保留科技+公用事业行业的股票
df = df[(df["月份"] >= "2015-01") & (df["月份"] <= "2025-12")].copy()
print(f"2015—2025 面板观测（入样行业）：{len(df)} 行，股票 {df['股票代码'].nunique()} 只")

# ---------- 每股平均月收益率（≥24 个有效月） ----------
g = df.groupby(["股票代码", "Q004分组"])["月收益率"].agg(有效月数="count", 平均月收益率="mean").reset_index()
g = g[g["有效月数"] >= 24].copy()
print(f"满足 ≥24 个有效月的股票：{len(g)} 只（剔除 {df['股票代码'].nunique() - len(g)} 只）")

tech = g.loc[g["Q004分组"] == "科技行业", "平均月收益率"].dropna().to_numpy()
util = g.loc[g["Q004分组"] == "公用事业行业", "平均月收益率"].dropna().to_numpy()
print(f"科技组：{len(tech)} 只，公用事业组：{len(util)} 只")

# ---------- 等方差双侧 t 检验（5% 显著性水平） ----------
n1, n2 = len(tech), len(util)
m1, m2 = tech.mean(), util.mean()
s1, s2 = tech.std(ddof=1), util.std(ddof=1)
sp2 = ((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2)   # 合并方差
sp = np.sqrt(sp2)
t_stat, p_val = stats.ttest_ind(tech, util, equal_var=True)
df_free = n1 + n2 - 2
diff = m1 - m2
se = sp * np.sqrt(1 / n1 + 1 / n2)
tcrit = stats.t.ppf(0.975, df_free)
ci_lo, ci_hi = diff - tcrit * se, diff + tcrit * se

print("\n===== Q004 检验结果 =====")
print(f"科技组（电子+计算机+通信+电力设备）：n={n1}，均值={m1:.6f}，标准差={s1:.6f}")
print(f"公用事业组：n={n2}，均值={m2:.6f}，标准差={s2:.6f}")
print(f"均值差（科技-公用）={diff:.6f}")
print(f"合并方差 sp²={sp2:.8f}，合并标准差 sp={sp:.6f}")
print(f"t={t_stat:.6f}，df={df_free}，p={p_val:.8g}")
print(f"均值差 95% CI = [{ci_lo:.6f}, {ci_hi:.6f}]，tcrit(0.975,{df_free})={tcrit:.4f}")
print(f"5% 水平下 {'拒绝' if p_val < 0.05 else '不能拒绝'}两组均值相等的原假设")

res_tbl = pd.DataFrame([
    {"项目": "科技组股票数 n1", "数值": n1},
    {"项目": "公用事业组股票数 n2", "数值": n2},
    {"项目": "科技组平均月收益率（个股均值）", "数值": m1},
    {"项目": "公用事业组平均月收益率（个股均值）", "数值": m2},
    {"项目": "科技组标准差（ddof=1）", "数值": s1},
    {"项目": "公用事业组标准差（ddof=1）", "数值": s2},
    {"项目": "均值差（科技-公用）", "数值": diff},
    {"项目": "合并方差 sp²", "数值": sp2},
    {"项目": "合并标准差 sp", "数值": sp},
    {"项目": "t 统计量", "数值": t_stat},
    {"项目": "自由度 df", "数值": df_free},
    {"项目": "p 值（双侧）", "数值": p_val},
    {"项目": "均值差95%CI下限", "数值": ci_lo},
    {"项目": "均值差95%CI上限", "数值": ci_hi},
    {"项目": "5%水平是否拒绝 H0", "数值": "是" if p_val < 0.05 else "否"},
    {"项目": "科技组个股有效月数中位数", "数值": float(g.loc[g['Q004分组'] == '科技行业', '有效月数'].median())},
    {"项目": "公用事业组个股有效月数中位数", "数值": float(g.loc[g['Q004分组'] == '公用事业行业', '有效月数'].median())},
])
res_tbl.to_csv(os.path.join(OUT, "两组比较结果表.csv"), index=False, encoding="utf-8-sig")
g.to_csv(os.path.join(OUT, "个股平均月收益率明细.csv"), index=False, encoding="utf-8-sig")

# ---------- 两组分布图 ----------
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(tech, bins=30, alpha=0.55, color="#C44E52", label=f"科技行业（n={n1}）", density=True)
ax.hist(util, bins=30, alpha=0.55, color="#55A868", label=f"公用事业（n={n2}）", density=True)
ax.axvline(m1, color="#C44E52", ls="--", lw=1.6, label=f"科技组均值 {m1:.4f}")
ax.axvline(m2, color="#55A868", ls="--", lw=1.6, label=f"公用组均值 {m2:.4f}")
ax.set_title("科技 vs 公用事业：个股 2015—2025 平均月收益率分布（每股≥24个有效月）", fontsize=12)
ax.set_xlabel("个股平均月收益率")
ax.set_ylabel("密度")
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "两组分布图.png"), dpi=150)
plt.close(fig)

print("\n年度化口径参考：科技组年化 ≈ {}，公用组年化 ≈ {}（月均值×12，几何近似）".format(
    round(m1 * 12, 6), round(m2 * 12, 6)))
print("输出目录:", OUT)
