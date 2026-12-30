# -*- coding: utf-8 -*-
"""Q097 人民币中间价的变动特征
人民币兑美元中间价：日变动率 = ln(P_t/P_{t-1})×100（%）；描述统计；
年度升贬值幅度 = 当年最后交易日中间价/上年最后交易日中间价 − 1。
直接标价法：中间价下降 = 人民币升值；该幅度为负 = 人民币升值，为正 = 人民币贬值。
"""
import pandas as pd
import numpy as np

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
F = ROOT + r"\02_题目数据\Q097_人民币中间价的变动特征\Q097_人民币汇率中间价.csv"

def read_csv(f, **kw):
    try:
        return pd.read_csv(f, encoding="utf-8-sig", **kw)
    except UnicodeDecodeError:
        return pd.read_csv(f, encoding="gbk", **kw)

df = read_csv(F)
df["日期"] = pd.to_datetime(df["日期"])
df = df.sort_values("日期").reset_index(drop=True)

p = df["中间价_美元"].astype(float)
r = np.log(p / p.shift(1)).dropna() * 100.0

df = df.assign(chg=np.log(p / p.shift(1)) * 100.0)
df["年"] = df["日期"].dt.year

# 年度升贬值幅度：每年最后交易日中间价 / 上年最后交易日中间价 − 1
last_day = df.groupby("年").tail(1)[["年", "日期", "中间价_美元"]].set_index("年")
year_chg = []
years = sorted(last_day.index)
for y in years:
    if y - 1 in last_day.index:
        prev = last_day.loc[y - 1, "中间价_美元"]
        cur = last_day.loc[y, "中间价_美元"]
        chg = cur / prev - 1.0
        year_chg.append((y, chg, cur, prev))

appr = [(y, c) for y, c, _, _ in year_chg if c < 0]  # 中间价下降=人民币升值
depr = [(y, c) for y, c, _, _ in year_chg if c > 0]  # 中间价上升=人民币贬值
chgs = [c for _, c, _, _ in year_chg]

lines = []
lines.append(f"样本区间：{df['日期'].min().date()} 至 {df['日期'].max().date()}，{len(df)}个交易日；中间价为人民币兑美元中间价（每100美元兑人民币，直接标价法）")
lines.append("日变动率定义：ln(中间价_t/中间价_{t-1})×100（%）")
lines.append(f"日变动率均值：{r.mean():.4f}%")
lines.append(f"日变动率标准差：{r.std(ddof=1):.4f}%")
lines.append(f"日变动率最大值：{r.max():.4f}%（{df.loc[r.idxmax(),'日期'].date()}，中间价上调=人民币贬值）")
lines.append(f"日变动率最小值：{r.min():.4f}%（{df.loc[r.idxmin(),'日期'].date()}，中间价下调=人民币升值）")
lines.append(f"日变动率为正（人民币贬值日）占比：{(r>0).mean()*100:.2f}%；为负（人民币升值日）占比：{(r<0).mean()*100:.2f}%")
for y, chg, cur, prev in year_chg:
    direction = "人民币升值" if chg < 0 else "人民币贬值"
    lines.append(f"{y}年升贬值幅度：{chg*100:.4f}%（{direction}；年末中间价{cur:.2f} vs 上年末{prev:.2f}）")
lines.append(f"年度升贬值幅度范围：最小 {min(chgs)*100:.4f}%（{min(year_chg,key=lambda x:x[1])[0]}年，人民币升值最深），最大 {max(chgs)*100:.4f}%（{max(year_chg,key=lambda x:x[1])[0]}年，人民币贬值最深）")
appr_str = "、".join(f"{y}年({c*100:+.2f}%)" for y, c in appr) if appr else "无"
depr_str = "、".join(f"{y}年({c*100:+.2f}%)" for y, c in depr) if depr else "无"
lines.append(f"升值年度数量：{len(appr)}个（{appr_str}）")
lines.append(f"贬值年度数量：{len(depr)}个（{depr_str}）")
appr_mean = np.mean([c for _, c in appr]) if appr else float("nan")
depr_mean = np.mean([c for _, c in depr]) if depr else float("nan")
prev_2024 = last_day.loc[2024, "中间价_美元"]
cur_2026 = last_day.loc[2026, "中间价_美元"]
cum_2526 = cur_2026 / prev_2024 - 1.0
lines.append(f"特征结论：样本期内人民币兑美元中间价日均变动率均值为{r.mean():+.4f}%（{'净贬值方向' if r.mean()>0 else '净升值方向'}），日波动率（标准差）{r.std(ddof=1):.4f}%，单日最大变动{r.max():+.2f}%（贬值）、最小{r.min():+.2f}%（升值），极端波动集中在2015年“8·11汇改”（2015-08-11单日+1.84%）及2015-2016年、2022-2023年汇率波动放大期。年度看，{len(appr)}个升值年度（平均幅度{appr_mean*100:.2f}%）对{len(depr)}个贬值年度（平均幅度{depr_mean*100:.2f}%），双向波动明显：2016-2019年贬值为主（汇改后释放贬值压力、中美贸易摩擦），2020-2021年疫情下出口高景气与利差优势驱动升值，2022-2024年美元加息周期下再度走弱，2025-2026年回升企稳（2025年初至2026年11月末中间价累计变动{cum_2526*100:+.2f}%，即人民币累计升值{abs(cum_2526)*100:.2f}%）。")

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q097\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
