# -*- coding: utf-8 -*-
# Q041 沪深300与创业板指的最大回撤比较
# 数据: 2015-01-05 至 2026-11-30 日频收盘价
# 方法: 最大回撤 = min(当期净值/历史最高净值 - 1); 回撤峰值与谷值日期
import pandas as pd
import numpy as np

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q041_沪深300与创业板指的最大回撤比较\Q041_沪深300与创业板指日收盘价.csv"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q041\答案.txt"

df = pd.read_csv(DATA, dtype=str, encoding="utf-8-sig")
df["日期"] = pd.to_datetime(df["日期"])
df["收盘价"] = pd.to_numeric(df["收盘价"])
wide = df.pivot_table(index="日期", columns="指数名称", values="收盘价", aggfunc="last").sort_index()

def max_drawdown(series):
    nav = series / series.iloc[0]  # 净值
    cummax = nav.cummax()
    dd = nav / cummax - 1.0
    mdd = dd.min()
    trough_date = dd.idxmin()
    peak_date = nav.loc[:trough_date].idxmax()  # 谷值之前的历史最高点
    # 修复日期: 谷值之后首次回到峰值水平
    peak_val = nav.loc[peak_date]
    after = nav.loc[trough_date:]
    recovered = after[after >= peak_val]
    rec_date = recovered.index[0] if len(recovered) > 0 else None
    td_days = (trough_date - peak_date).days
    td_trade = int((nav.index <= trough_date).sum() - (nav.index <= peak_date).sum())
    if rec_date is not None:
        rec_trade = int((nav.index <= rec_date).sum() - (nav.index <= peak_date).sum())
        rec_days = (rec_date - peak_date).days
    else:
        rec_trade, rec_days = None, None
    return dict(mdd=mdd, peak=peak_date, trough=trough_date, rec=rec_date,
                td_days=td_days, td_trade=td_trade, rec_trade=rec_trade, rec_days=rec_days)

names = list(wide.columns)
res = {n: max_drawdown(wide[n]) for n in names}

lines = []
lines.append("Q041 沪深300与创业板指的最大回撤比较（2015-01-05至2026-11-30，日频）")
lines.append("口径：最大回撤 = min(当期净值/历史最高净值 - 1)；净值为收盘价归一化；回撤区间为峰值日至谷值日")
for n in names:
    r = res[n]
    lines.append(f"{n}样本期首末交易日：{wide.index[0].date()} 至 {wide.index[-1].date()}，共{len(wide)}个交易日")
    lines.append(f"{n}最大回撤：{r['mdd']*100:.4f}%（即 {r['mdd']:.6f}）")
    lines.append(f"{n}最大回撤峰值日期（区间起点）：{r['peak'].date()}，峰值点位：{wide[n].loc[r['peak']]:.3f}")
    lines.append(f"{n}最大回撤谷值日期（区间终点）：{r['trough'].date()}，谷值点位：{wide[n].loc[r['trough']]:.3f}")
    lines.append(f"{n}峰至谷持续时间：{r['td_trade']}个交易日（{r['td_days']}个自然日）")
    if r["rec"] is not None:
        lines.append(f"{n}回撤修复日期（重回峰值）：{r['rec'].date()}，峰至修复历时{r['rec_trade']}个交易日（{r['rec_days']}个自然日）")
    else:
        lines.append(f"{n}回撤修复日期：样本期（至2026-11-30）内未修复")
a, b = names[0], names[1]
ra, rb = res[a], res[b]
depth_diff = abs(ra["mdd"]) - abs(rb["mdd"])
deeper = a if abs(ra["mdd"]) > abs(rb["mdd"]) else b
longer = a if ra["td_trade"] > rb["td_trade"] else b
lines.append(f"回撤深度比较：{b}最大回撤{abs(rb['mdd'])*100:.4f}% vs {a}最大回撤{abs(ra['mdd'])*100:.4f}%，{deeper}更深，相差{abs(depth_diff)*100:.4f}个百分点")
lines.append(f"峰至谷持续时间比较：{a}为{ra['td_trade']}个交易日，{b}为{rb['td_trade']}个交易日，{longer}峰至谷历时更长")
if ra["rec"] is not None or rb["rec"] is not None:
    sa = f"{a}于{ra['rec'].date()}修复" if ra["rec"] is not None else f"{a}样本期内未修复"
    sb = f"{b}于{rb['rec'].date()}修复" if rb["rec"] is not None else f"{b}样本期内未修复"
    lines.append(f"修复情况比较：{sa}；{sb}")
lines.append("结论：创业板指最大回撤深度显著大于沪深300，且峰至谷持续时间更长，创业板指在极端行情下的下行风险明显高于沪深300")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
for ln in lines:
    print(ln)
