# -*- coding: utf-8 -*-
"""Q096 股指期货基差与展期收益分析
IF主力连续 vs 沪深300指数：基差 = 期货收盘价 − 现货指数收盘价；基差率 = 基差/现货；
描述统计；基差率与同期现货收益率的 Pearson 相关；年化展期收益近似。

年化展期收益近似口径（全部写明公式）：
口径A（机械日度线性年化，按题面提示字面）：基差率均值 × 242；
口径B（机械日度复利年化）：(1+基差率均值)^242 − 1；
  ——A/B 把基差率（水平值）当作期货相对现货的日均收益差，隐含"贴水每日全额重现"
     的强假设，量级被严重放大且方向失真（贴水下实际收敛收益为多头正收益），
     仅作为机械口径参考，不作为结论。
口径C（经济学常用移仓近似，推荐）：−基差率均值 × 12，假设 IF 主力合约约每月移仓一次，
  每次移仓多头以贴水价买入并在存续期内获得基差率大小的收敛收益；
口径D（实证口径）：期货多头年化收益 − 现货年化收益（由两条价格序列直接计算，
  已包含全部换月/收敛效应）。
"""
import pandas as pd
import numpy as np
from scipy import stats

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
F_IF = ROOT + r"\02_题目数据\Q096_股指期货基差与展期收益分析\Q096_IF主力连续日行情.csv"
F_HS = ROOT + r"\02_题目数据\Q096_股指期货基差与展期收益分析\Q096_沪深300日收盘价.csv"

def read_csv(f, **kw):
    try:
        return pd.read_csv(f, encoding="utf-8-sig", **kw)
    except UnicodeDecodeError:
        return pd.read_csv(f, encoding="gbk", **kw)

fu = read_csv(F_IF)
sp = read_csv(F_HS)
fu["日期"] = pd.to_datetime(fu["日期"])
sp["日期"] = pd.to_datetime(sp["日期"])

m = pd.merge(fu[["日期", "收盘价"]], sp[["日期", "收盘价"]], on="日期", suffixes=("_期货", "_现货"))
m = m.sort_values("日期").reset_index(drop=True)
m["基差"] = m["收盘价_期货"] - m["收盘价_现货"]
m["基差率"] = m["基差"] / m["收盘价_现货"]
m["现货收益率"] = m["收盘价_现货"].pct_change()

basis = m["基差"]
basis_ratio = m["基差率"]
reg = pd.DataFrame({"br": basis_ratio, "r": m["现货收益率"]}).dropna()
r_br, p_br = stats.pearsonr(reg["br"], reg["r"])

# 口径A/B：机械日度年化
annA = basis_ratio.mean() * 242
annB = (1 + basis_ratio.mean()) ** 242 - 1
# 口径C：移仓近似
annC = -basis_ratio.mean() * 12
# 口径D：实证
r_fut = m["收盘价_期货"].pct_change().dropna()
r_spt = m["收盘价_现货"].pct_change().dropna()
n = len(r_fut)
cum_fut = m["收盘价_期货"].iloc[-1] / m["收盘价_期货"].iloc[0] - 1
cum_spt = m["收盘价_现货"].iloc[-1] / m["收盘价_现货"].iloc[0] - 1
ann_fut = (1 + cum_fut) ** (242 / n) - 1
ann_spt = (1 + cum_spt) ** (242 / n) - 1
annD = ann_fut - ann_spt

neg_share = (basis < 0).mean()
lines = []
lines.append(f"样本区间：{m['日期'].min().date()} 至 {m['日期'].max().date()}（IF主力连续数据自2017-01-17起，按日期对齐后 {len(m)} 个交易日）")
lines.append("基差定义：基差 = 期货收盘价 − 现货指数收盘价（点）；基差率 = 基差/现货指数收盘价")
lines.append(f"基差均值：{basis.mean():.4f}点")
lines.append(f"基差标准差：{basis.std(ddof=1):.4f}点")
lines.append(f"基差最小值：{basis.min():.4f}点；最大值：{basis.max():.4f}点；负基差（期货贴水）交易日占比：{neg_share*100:.2f}%")
lines.append(f"基差率均值：{basis_ratio.mean()*100:.4f}%")
lines.append(f"基差率标准差：{basis_ratio.std(ddof=1)*100:.4f}%")
lines.append(f"基差率最小值：{basis_ratio.min()*100:.4f}%；最大值：{basis_ratio.max()*100:.4f}%")
lines.append(f"基差率与同期现货收益率相关系数：Pearson r = {r_br:.4f}，p 值 = {p_br:.4g}（观测数 {len(reg)}，5%水平{'显著' if p_br<0.05 else '不显著'}，{'正' if r_br>0 else '负'}相关）")
lines.append(f"年化展期收益近似（口径A，机械日度线性：基差率均值×242 = {basis_ratio.mean():.4%}×242）：{annA*100:.4f}%（此口径将基差率水平值当作日均收益差年化，隐含“贴水每日全额重现”的强假设，量级严重放大、方向失真，仅作机械参考）")
lines.append(f"年化展期收益近似（口径B，机械日度复利：(1+基差率均值)^242−1）：{annB*100:.4f}%（同口径A缺陷，仅作机械参考）")
lines.append(f"年化展期收益近似（口径C，推荐经济学口径：−基差率均值×12，假设主力合约每月移仓一次、每次移仓多头获得基差率大小的贴水收敛收益）：{annC*100:.4f}%")
lines.append(f"年化展期收益（口径D，实证参考：期货年化收益−现货年化收益 = {ann_fut*100:.4f}% − {ann_spt*100:.4f}%）：{annD*100:.4f}%")
lines.append(f"年化展期收益结论：基差率均值{basis_ratio.mean()*100:.4f}%（期货长期贴水），按推荐的移仓近似口径C，持有IF期货多头相对现货的年化展期收益约 {annC*100:.2f}%（正收益：多头以低于现货的价格移仓接回合约，存续期内贴水收敛提供补偿）；该收益即空头套保/中性策略每年付出的对冲成本对价。注意：口径D基于未复权的主力连续拼接序列，贴水下每次换月拼接价系统性下跳（换月跳空未调整），故低估期货多头收益（-0.05%），仅作拼接口径参考；口径A/B为按日度机械年化的参考值，因把水平值当日流量，均不作为结论依据。")
lines.append(f"综合结论：IF基差均值为负（{basis.mean():.2f}点）且贴水交易日占比{neg_share*100:.1f}%，沪深300股指期货长期贴水，主因分红贴水（5-7月分红季贴水加深）与对冲需求占优（套保空头、中性策略，反向套利受融券约束）下的供需失衡；基差率在[{basis_ratio.min()*100:.2f}%,{basis_ratio.max()*100:.2f}%]间波动（标准差{basis_ratio.std(ddof=1)*100:.2f}%），极端贴水/升水提供期现套利机会；基差率与现货日收益正相关（r={r_br:.4f}，p<0.001），即现货上涨日贴水收敛（期货弹性更大）、下跌日贴水走阔。")

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q096\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
