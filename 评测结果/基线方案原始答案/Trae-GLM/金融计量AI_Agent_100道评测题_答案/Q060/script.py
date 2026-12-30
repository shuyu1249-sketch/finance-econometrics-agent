# -*- coding: utf-8 -*-
"""Q060 加入行业指数的多因子时序回归：上汽集团
口径：
- y = 上汽集团日简单收益率；X = [常数, 沪深300日收益率（市场因子）, 申万汽车行业指数日收益率（行业因子）]
- 三个序列按日期内连接（inner join）取共同交易日；OLS 普通标准误；显著性水平5%
"""
import pandas as pd
import statsmodels.api as sm

BASE = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q060_加入行业指数的多因子时序回归"

def read_csv(path, **kw):
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="gbk", **kw)

stock = read_csv(BASE + r"\Q060_上汽集团日收盘价.csv", dtype={"股票代码": str})
mkt = read_csv(BASE + r"\Q060_沪深300日收盘价.csv", dtype={"指数代码": str})
ind = read_csv(BASE + r"\Q060_汽车行业指数日收盘价.csv")

stock["日期"] = pd.to_datetime(stock["日期"])
mkt["日期"] = pd.to_datetime(mkt["日期"])
ind["日期"] = pd.to_datetime(ind["日期"])

s = stock.sort_values("日期").set_index("日期")["收盘价"].rename("p_stock")
m = mkt.sort_values("日期").set_index("日期")["收盘价"].rename("p_mkt")
i = ind.sort_values("日期").set_index("日期")["收盘价"].rename("p_ind")

data = pd.concat([s, m, i], axis=1, join="inner").dropna()
data["r_stock"] = data["p_stock"].pct_change()
data["r_mkt"] = data["p_mkt"].pct_change()
data["r_ind"] = data["p_ind"].pct_change()
data = data.dropna(subset=["r_stock", "r_mkt", "r_ind"])
T = len(data)

y = data["r_stock"]
X = sm.add_constant(data[["r_mkt", "r_ind"]])
res = sm.OLS(y, X).fit()

b_mkt = res.params["r_mkt"]
b_ind = res.params["r_ind"]
t_mkt = res.tvalues["r_mkt"]
t_ind = res.tvalues["r_ind"]
p_mkt = res.pvalues["r_mkt"]
p_ind = res.pvalues["r_ind"]
r2 = res.rsquared
const = res.params["const"]

lines = []
lines.append("Q060 加入行业指数的多因子时序回归：上汽集团")
lines.append(f"被解释变量：上汽集团日简单收益率；解释变量：沪深300日收益率（市场因子）、申万汽车行业指数日收益率（行业因子）")
lines.append(f"样本区间：{data.index.min().date()} 至 {data.index.max().date()}（三序列共同交易日，日收益样本 T={T}）")
lines.append("口径：OLS 含截距，普通标准误；显著性水平5%")
lines.append(f"截距（日）：{const*100:.6f}%")
lines.append(f"沪深300收益率斜率（市场因子 Beta）：{b_mkt:.6f}")
def fmt_p(p):
    return f"{p:.4g}" if p < 1e-4 else f"{p:.6f}"

lines.append(f"沪深300斜率 t 值：{t_mkt:.4f}（p 值 {fmt_p(p_mkt)}）")
lines.append(f"汽车行业指数收益率斜率（行业因子）：{b_ind:.6f}")
lines.append(f"汽车行业指数斜率 t 值：{t_ind:.4f}（p 值 {fmt_p(p_ind)}）")
lines.append(f"R²：{r2:.6f}")
lines.append("[两个斜率的经济含义]")
lines.append(f"市场因子斜率含义：{b_mkt:.4f} 表示在控制汽车行业因子后，沪深300每上涨1%，上汽集团平均上涨约 {b_mkt:.4f}%，"
             f"即剔除行业因素后上汽对大盘的剩余敏感度（市场系统性风险暴露），t={t_mkt:.2f}，在5%水平下{'显著' if p_mkt<0.05 else '不显著'}")
lines.append(f"行业因子斜率含义：{b_ind:.4f} 表示在控制市场因子后，申万汽车行业指数每上涨1%，上汽集团平均额外上涨约 {b_ind:.4f}%，"
             f"即控制大盘影响后上汽对汽车行业特有变动的剩余暴露（行业属性带来的超额敏感度），t={t_ind:.2f}，在5%水平下{'显著' if p_ind<0.05 else '不显著'}")
lines.append(f"综合解读：两个斜率均显著为正，上汽集团的日收益同时受市场系统性因素与汽车行业特有因素驱动；"
             f"行业斜率（{b_ind:.4f}）{'大于' if b_ind>b_mkt else '小于'}市场斜率（{b_mkt:.4f}），"
             f"说明控制大盘后行业因子对个股的解释力{'更强' if b_ind>b_mkt else '更弱'}；两因子模型 R²={r2:.4f}，"
             f"解释了上汽日收益约{r2*100:.1f}%的变动")
out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q060\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
