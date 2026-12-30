# -*- coding: utf-8 -*-
"""Q091 信用利差的计算与走势分析
信用利差 = AAA中票5年收益率 − 国债5年收益率（按日期对齐，单位：%）
"""
import pandas as pd
import numpy as np

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
F_GOV = ROOT + r"\02_题目数据\Q091_信用利差的计算与走势分析\Q091_国债5年期收益率.csv"
F_AAA = ROOT + r"\02_题目数据\Q091_信用利差的计算与走势分析\Q091_AAA中票5年期收益率.csv"

def read_csv(f):
    try:
        return pd.read_csv(f, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(f, encoding="gbk")

gov = read_csv(F_GOV)
aaa = read_csv(F_AAA)
gov["日期"] = pd.to_datetime(gov["日期"])
aaa["日期"] = pd.to_datetime(aaa["日期"])

m = pd.merge(gov, aaa, on="日期", suffixes=("_国债", "_AAA"))
m = m.sort_values("日期").reset_index(drop=True)
m["利差"] = m["收益率_5年_AAA"] - m["收益率_5年_国债"]

sp = m["利差"]
n = len(sp)
mean_ = sp.mean()
std_ = sp.std(ddof=1)
mn = sp.min()
mx = sp.max()
i_min = sp.idxmin()
i_max = sp.idxmax()

m["年"] = m["日期"].dt.year
year_mean = m.groupby("年")["利差"].mean()
year_n = m.groupby("年")["利差"].size()
year_max_y = year_mean.idxmax()
year_min_y = year_mean.idxmin()

# 阶段划分：按三年段粗略观察
m["阶段"] = pd.cut(m["年"], bins=[2014, 2017, 2020, 2023, 2026],
                   labels=["2015-2017", "2018-2020", "2021-2023", "2024-2026"])
stage_mean = m.groupby("阶段", observed=True)["利差"].mean()

lines = []
lines.append(f"样本区间：{m['日期'].min().date()} 至 {m['日期'].max().date()}（按日期对齐后 {n} 个交易日）")
lines.append(f"信用利差定义：AAA中票5年期收益率 − 国债5年期收益率（单位：%）")
lines.append(f"信用利差均值：{mean_:.4f}%")
lines.append(f"信用利差标准差：{std_:.4f}%")
lines.append(f"信用利差最小值：{mn:.4f}%（日期 {m.loc[i_min,'日期'].date()}）")
lines.append(f"信用利差最大值：{mx:.4f}%（日期 {m.loc[i_max,'日期'].date()}）")
for y in year_mean.index:
    lines.append(f"{y}年利差均值：{year_mean[y]:.4f}%（{year_n[y]}个观测）")
lines.append(f"年度均值最高年份：{year_max_y}年（{year_mean[year_max_y]:.4f}%）")
lines.append(f"年度均值最低年份：{year_min_y}年（{year_mean[year_min_y]:.4f}%）")
for s in stage_mean.index:
    lines.append(f"阶段均值 {s}：{stage_mean[s]:.4f}%")
lines.append(f"阶段性变化结论：利差呈“前高后低、中枢下移”的阶段特征。第一阶段2015-2016年（2015年均{year_mean.get(2015, float('nan')):.2f}%、2016年{year_mean.get(2016, float('nan')):.2f}%）处于中高位，信用违约潮初起；第二阶段2017-2018年升至最高（2018年均{year_mean.get(2018, float('nan')):.2f}%，单日峰值{mx:.2f}%出现于{m.loc[i_max,'日期'].date()}），主因金融去杠杆、资管新规收紧与信用风险事件频发推高信用溢价；第三阶段2019-2020年回落至0.89%-0.95%；第四阶段2021-2023年低位徘徊（0.60%-0.73%），宽松流动性下信用债配置需求旺盛；第五阶段2024-2026年进一步压缩至历史最低区间（阶段均值约{stage_mean.get('2024-2026', float('nan')):.2f}%，2024-07-30触及样本最低{mn:.2f}%），反映资产荒下机构配置力量（理财、保险票息策略）对信用利差的系统性压缩，AAA级信用风险溢价定价极薄。")

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q091\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
