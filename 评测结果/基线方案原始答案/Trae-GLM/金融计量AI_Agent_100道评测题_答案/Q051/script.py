# -*- coding: utf-8 -*-
"""Q051 等权组合与市值加权组合的收益风险比较
口径：
- 日简单收益率 = 收盘价逐日 pct_change（各股票独立，停牌日缺失、复牌首日为相对停牌前收盘的真实收益）
- 等权组合：每日再平衡，对当日有收益的股票等权平均
- 流通市值加权：以前一日流通市值（前收盘价×流通股本，价格与股本缺失时向前填充）为权重，
  对当日有收益的股票归一化（避免前视偏差）
- 年化收益 = (1+累计收益)^(242/n) - 1；年化波动 = 日收益样本标准差(ddof=1)×sqrt(242)；
  最大回撤 = 累计净值相对历史峰值的最大跌幅
"""
import numpy as np
import pandas as pd

PATH = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q051_等权组合与市值加权组合的收益风险比较\Q051_五只股票日行情.csv"
ANN = 242

try:
    df = pd.read_csv(PATH, encoding="utf-8-sig", dtype={"股票代码": str})
except UnicodeDecodeError:
    df = pd.read_csv(PATH, encoding="gbk", dtype={"股票代码": str})
df["日期"] = pd.to_datetime(df["日期"])
df = df.sort_values("日期")

price = df.pivot_table(index="日期", columns="股票名称", values="收盘价").sort_index()
shares = df.pivot_table(index="日期", columns="股票名称", values="流通股本_股").sort_index().ffill()
ret = price.pct_change()                      # 各股票日简单收益（停牌日 NaN）
mktcap = price.ffill() * shares               # 流通市值（停牌期间按前收盘计，保持权重连续）
w_prev = mktcap.shift(1)                      # 前一日市值权重

# 等权组合日收益：当日有收益的股票等权平均
ret_ew = ret.mean(axis=1, skipna=True)

# 市值加权日收益：前一日市值权重在当日有收益的股票内归一化
valid = ret.notna() & w_prev.notna()
w_norm = w_prev.where(valid)
w_norm = w_norm.div(w_norm.sum(axis=1), axis=0)
ret_vw = (w_norm * ret).sum(axis=1, skipna=True).where(valid.any(axis=1))

def perf(r, name):
    r = r.dropna()
    n = len(r)
    cum = np.prod(1 + r) - 1
    ann_ret = (1 + cum) ** (ANN / n) - 1
    ann_vol = r.std(ddof=1) * np.sqrt(ANN)
    nav = (1 + r).cumprod()
    dd = nav / nav.cummax() - 1
    mdd = dd.min()
    return {
        "组合": name, "样本日数 n": n,
        "累计收益": cum, "年化收益": ann_ret, "年化波动": ann_vol, "最大回撤": mdd,
    }

res_ew = perf(ret_ew, "等权")
res_vw = perf(ret_vw, "流通市值加权")

lines = []
lines.append("Q051 等权组合与市值加权组合的收益风险比较")
lines.append(f"数据区间：{price.index.min().date()} 至 {price.index.max().date()}（日频，共{price.shape[0]}个交易日）")
lines.append("五只股票：招商银行、贵州茅台、长江电力、中国平安、紫金矿业")
lines.append("口径：日简单收益率；等权组合每日再平衡（停牌股当日不参与）；市值加权用前一日流通市值（前收盘价×流通股本）权重归一化；年化收益=(1+累计)^(242/n)-1；年化波动=日收益std×√242；最大回撤按累计净值")
for res in (res_ew, res_vw):
    tag = res["组合"]
    lines.append(f"[{tag}组合]")
    lines.append(f"样本日数 n：{res['样本日数 n']}")
    lines.append(f"累计收益：{res['累计收益']*100:.4f}%")
    lines.append(f"年化收益：{res['年化收益']*100:.4f}%")
    lines.append(f"年化波动：{res['年化波动']*100:.4f}%")
    lines.append(f"最大回撤：{res['最大回撤']*100:.4f}%")
diff_ret = res_ew["年化收益"] - res_vw["年化收益"]
diff_vol = res_ew["年化波动"] - res_vw["年化波动"]
diff_mdd = res_ew["最大回撤"] - res_vw["最大回撤"]
lines.append("[差异与结论]")
lines.append(f"年化收益差（等权-市值加权）：{diff_ret*100:+.4f}个百分点")
lines.append(f"年化波动差（等权-市值加权）：{diff_vol*100:+.4f}个百分点")
lines.append(f"最大回撤差（等权-市值加权）：{diff_mdd*100:+.4f}个百分点")
if diff_ret > 0 and diff_vol < 0:
    concl = (f"等权组合年化收益（{res_ew['年化收益']*100:.2f}%）高于市值加权（{res_vw['年化收益']*100:.2f}%），"
             f"年化波动（{res_ew['年化波动']*100:.2f}%）与最大回撤（{res_ew['最大回撤']*100:.2f}%）均低于市值加权"
             f"（{res_vw['年化波动']*100:.2f}% / {res_vw['最大回撤']*100:.2f}%），等权组合在本样本内收益与风险两方面均占优，"
             f"等权偏离大市值权重（茅台、平安等）并向小市值股票（紫金矿业等）倾斜，样本期内小市值表现更强所致")
elif diff_ret > 0 and diff_vol > 0:
    concl = (f"等权组合年化收益（{res_ew['年化收益']*100:.2f}%）高于市值加权（{res_vw['年化收益']*100:.2f}%），"
             f"但年化波动（{res_ew['年化波动']*100:.2f}%）也高于市值加权（{res_vw['年化波动']*100:.2f}%），"
             f"等权组合以更高波动换取更高收益")
else:
    concl = (f"等权组合年化收益{res_ew['年化收益']*100:.2f}%、市值加权{res_vw['年化收益']*100:.2f}%；"
             f"等权年化波动{res_ew['年化波动']*100:.2f}%、市值加权{res_vw['年化波动']*100:.2f}%；"
             f"等权最大回撤{res_ew['最大回撤']*100:.2f}%、市值加权{res_vw['最大回撤']*100:.2f}%")
lines.append(f"结论：{concl}")

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q051\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
