# Q078 杠杆效应的EGARCH检验

- 部分：70题扩展评测
- 模块：波动率建模与在险价值
- 实验 ID：EXP20261224-0242
- 模型：deepseek
- 终态：succeeded
- 校验：passed
- 最终回答字符数：1608
- 错误：DeepSeek：第 1 次自动修正后执行成功，A10 判断任务已完成（随后进入 A12 独立校验与 A13 最终答案输出）｜自动纠错 1/3 次（修正后任务完成）｜独立校验：通过（通过 32 / 失败 0 / 无法验证 0）

## 题目

所属模块：波动率建模与在险价值
数据时间范围：2015-01-05至2026-11-30（日频）
所需字段：日期、指数代码、指数名称、收盘价
方法：EGARCH(1,1)；GARCH(1,1)；极大似然；显著性水平5%
完整题目：用 EGARCH(1,1) 检验沪深300指数收益率是否存在杠杆效应，并与对称 GARCH(1,1) 比较。
本题评分点（最终回答必须逐项给出，评分点优先于题面其他描述）：
1. EGARCH 的 γ 系数及其 p 值
2. EGARCH 的 α 与 β
3. GARCH 与 EGARCH 的 AIC
4. 杠杆效应结论
输出要求：全部结果以纯文本逐行给出，每条一行“项目：数值或结论”；不要求图表、表格或附件。最终回答必须覆盖上述全部评分点。

## 最终回答

样本期：2015-01-06 至 2026-11-30，有效样本量 2892（对数收益率，单位：小数；建模用百分比收益率）
EGARCH γ 系数：-0.014，标准误 0.019，t 值 -0.73，p 值 0.4684
EGARCH α 系数：0.183（t=5.22，p=0.0000）；β 系数：0.982（t=117.85，p=0.0000）
GARCH(1,1) AIC：9119.8069；EGARCH(1,1) AIC：9132.9021；AIC 更优模型：GARCH
GARCH(1,1) 参数：ω=0.025，α=0.080，β=0.907，α+β=0.987（满足 ω>0、α≥0、β≥0、α+β<1：True）
杠杆效应结论：EGARCH(1,1) 的 γ 系数在 5% 水平不显著，未发现显著杠杆效应
诊断：GARCH 标准化残差 LB(5) p=0.1453、LB(10) p=0.1305；EGARCH 标准化残差 LB(5) p=0.0956、LB(10) p=0.0933
ARCH-LM：GARCH LM(5) p=0.8087、LM(10) p=0.9391；EGARCH LM(5) p=0.2097、LM(10) p=0.5106
数据处理：按 指数代码+日期 去重（保留首条），剔除首行缺失收益率，收盘价极端值不剔除不缩尾，交易日缺口不补齐

关键指标（结构化结果）：
sample_size：2892
sample_start：2015-01-06
sample_end：2026-11-30
mean：4.22081e-05
std：0.0135663
median：0.000241012
min：-0.091542
max：0.0814199
skew：-0.738124
kurt：9.80533
garch_omega：0.0254277
garch_alpha：0.0799331
garch_beta：0.907149
garch_persistence：0.987082
garch_aic：9119.81
garch_bic：9143.69
egarch_omega：0.0171572
egarch_alpha：0.182753
egarch_gamma：-0.013875
egarch_beta：0.9816
se_beta_egarch_gamma：0.0191354
t_beta_egarch_gamma：-0.725097
p_beta_egarch_gamma：0.468393
se_beta_egarch_alpha：0.0350038
t_beta_egarch_alpha：5.22093
p_beta_egarch_alpha：1.78027e-07
se_beta_egarch_beta：0.00832941
t_beta_egarch_beta：117.847
p_beta_egarch_beta：0
egarch_aic：9132.9
egarch_bic：9162.75
aic_diff_egarch_minus_garch：13.0951
garch_std_resid_lb5_p：0.145304
garch_std_resid_lb10_p：0.130508
egarch_std_resid_lb5_p：0.0956327
egarch_std_resid_lb10_p：0.0932785
garch_archlm5_p：0.80875
garch_archlm10_p：0.939145
egarch_archlm5_p：0.209743
egarch_archlm10_p：0.510563
garch_constraints_ok：是
leverage_effect_significant：否

## 校验失败项

无。