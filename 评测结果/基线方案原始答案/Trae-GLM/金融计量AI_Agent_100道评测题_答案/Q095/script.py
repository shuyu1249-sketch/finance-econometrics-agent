# -*- coding: utf-8 -*-
"""Q095 商品期货收益率的相关性结构
八个商品期货主力连续：日简单收益率，按共同交易区间成对完整观测计算 Pearson 两两相关。
"""
import pandas as pd
import numpy as np
from itertools import combinations

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
F = ROOT + r"\02_题目数据\Q095_商品期货收益率的相关性结构\Q095_八个商品期货主力连续日行情.csv"

def read_csv(f, **kw):
    try:
        return pd.read_csv(f, encoding="utf-8-sig", **kw)
    except UnicodeDecodeError:
        return pd.read_csv(f, encoding="gbk", **kw)

df = read_csv(F)
df["日期"] = pd.to_datetime(df["日期"])
df = df.sort_values("日期").reset_index(drop=True)
print("品种:", sorted(df["品种名称"].unique()))
print("合约:", sorted(df["合约代码"].unique()))
for v in sorted(df["品种名称"].unique()):
    sub = df[df["品种名称"] == v]
    print(v, sub["日期"].min().date(), "→", sub["日期"].max().date(), len(sub), "行")

wide = df.pivot_table(index="日期", columns="品种名称", values="收盘价")
wide = wide.sort_index()
rets = wide.pct_change()
corr = rets.corr()  # 成对完整观测

names = list(corr.columns)
pairs = []
for a, b in combinations(names, 2):
    r = corr.loc[a, b]
    n_obs = rets[[a, b]].dropna().shape[0]
    pairs.append((a, b, r, n_obs))

rs = np.array([p[2] for p in pairs])
avg_r = rs.mean()
pairs_sorted = sorted(pairs, key=lambda x: x[2])
low_pair = pairs_sorted[0]
high_pair = pairs_sorted[-1]

lines = []
lines.append(f"品种（8个）：{('、'.join(sorted(names)))}")
lines.append("方法：各品种主力连续收盘价的日简单收益率；Pearson 相关系数按成对完整观测计算（原油自2018-03-26上市起才有观测，其余品种对用其完整重叠区间）")
lines.append(f"两两相关系数对数：{len(pairs)}对")
lines.append(f"平均相关系数：{avg_r:.4f}")
lines.append(f"相关性最高的品种对：{high_pair[0]}—{high_pair[1]}，r = {high_pair[2]:.4f}（{high_pair[3]}个成对观测）")
lines.append(f"相关性最低的品种对：{low_pair[0]}—{low_pair[1]}，r = {low_pair[2]:.4f}（{low_pair[3]}个成对观测）")
for a, b, r, n in sorted(pairs, key=lambda x: -x[2]):
    lines.append(f"相关系数 {a}—{b}：{r:.4f}（n={n}）")
intra = {"贵金属": ("沪金", "沪银"), "能源化工": ("PTA", "原油"), "黑色系": ("螺纹钢", "铁矿石")}
intra_r = {k: corr.loc[v[0], v[1]] for k, v in intra.items()}
agg = [("沪铜", "沪银"), ("沪铜", "螺纹钢"), ("沪铜", "铁矿石"), ("沪金", "沪铜"), ("PTA", "沪铜"),
       ("原油", "沪铜"), ("原油", "铁矿石"), ("PTA", "豆粕"), ("沪铜", "豆粕"), ("PTA", "螺纹钢"), ("PTA", "铁矿石"),
       ("原油", "螺纹钢"), ("沪金", "豆粕"), ("沪金", "螺纹钢"), ("沪金", "铁矿石"), ("沪金", "PTA"), ("沪银", "豆粕"),
       ("沪银", "螺纹钢"), ("沪银", "铁矿石"), ("沪银", "PTA"), ("沪铜", "沪金"), ("原油", "豆粕"), ("原油", "沪金"),
       ("原油", "沪银"), ("原油", "PTA"), ("豆粕", "螺纹钢"), ("豆粕", "铁矿石")]
cross_r = np.array([corr.loc[a, b] for a, b in agg])
lines.append(f"相关性结构结论：平均相关系数{avg_r:.4f}，商品间整体联动偏弱，呈“板块内高、跨板块低”的块状结构。板块内部：贵金属沪金—沪银 r={intra_r['贵金属']:.4f}（最高，受避险情绪与实际利率共同驱动）；能源化工 PTA—原油 r={intra_r['能源化工']:.4f}（油价成本传导）；黑色系螺纹钢—铁矿石 r={intra_r['黑色系']:.4f}（共同受地产基建需求链驱动）。跨板块平均相关仅{cross_r.mean():.4f}，最低的原油—沪金 r={low_pair[2]:.4f}（能源与贵金属基本面相互独立），有色沪铜介于工业品与避险品之间与多数品种弱正相关（受全球宏观与制造业需求影响）。因此商品配置分散化应优先选择跨板块品种；原油因2018-03-26上市，含原油的品种对样本较短（约2105个成对观测）。")

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q095\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
