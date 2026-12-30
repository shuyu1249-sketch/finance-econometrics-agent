# Q028 中国股票市场收益与国债收益率VAR及Granger检验

- 部分：前30题基础评测
- 模块：第六模块 时间序列分析
- 实验 ID：EXP20261224-0153
- 模型：deepseek
- 终态：succeeded
- 校验：passed
- 最终回答字符数：1336
- 错误：DeepSeek：第 1 次自动修正后执行成功，A10 判断任务已完成（随后进入 A12 独立校验与 A13 最终答案输出）｜自动纠错 1/3 次（修正后任务完成）｜独立校验：通过（通过 46 / 失败 0 / 无法验证 1）

## 题目

检验中国股票市场收益与国债收益率之间的动态关系：构造月度序列，建立 VAR 模型并做双向 Granger 因果检验。

1、变量构造：由沪深300月末收盘计算月度收益率（%）；国债收益率数据先按日期排序再取月末值，差分得到月度变化（百分点）；合并对齐后报告样本期与月数。

2、平稳性：对两个序列分别做 ADF 检验，依据结果决定是否以水平形式进入 VAR（避免过度差分）。

3、定阶与估计：最大滞后 12 阶，以 AIC 主选并报告 BIC 对照；若信息准则选择 0 阶，最终模型必须为 VAR(0)（仅含常数），不得擅自改为 1 阶；若因经济含义坚持 1 阶，须同时报告 AIC/BIC 差异并明确说明“不是信息准则选择结果”。报告 AIC/BIC、有效样本量、稳定性诊断（特征根模）、残差相关与残差 Ljung–Box 结果；若特征根模大于 1，不得解释 IRF/FEVD，只能报告 Granger 检验并说明模型不稳定。

4、Granger 检验：分别检验“国债收益率变化 → 股票收益”与“股票收益 → 国债收益率变化”，报告 F 统计量、p 值与结论。

5、概念澄清：说明 Granger 因果检验的是“加入 x 的滞后项能否改善对 y 的预测”，不代表时间先后或经济结构因果；不能拒绝原假设只说明无证据表明存在线性预测关系，不等于两者无关，不得表述为“国债收益率导致股价变化”。

输出要求：平稳性检验表、信息准则表、VAR 系数表、Granger 检验表、序列图与定阶图、可复现的 Python 脚本。 以上内容均须在最终回答中直接给出；不要求另存 CSV、Excel、图片或独立脚本文件，未生成附件不扣分；图形可用数值表与文字描述替代。

【本题评分点】AIC/BIC 选定阶数、最大特征根模、国债→股票 Granger p 值、股票→国债 Granger p 值；并说明模型是否稳定、能否解释 IRF/FEVD（若为 VAR(0) 须明确写不能解释）。

## 最终回答

样本期 2010-02 至 2025-12，共 191 个月。ADF：股票收益 stat=-12.6656, p=0.0000（lag=0, nobs=190）；国债收益率变化 stat=-8.0818, p=0.0000（lag=1, nobs=189）。信息准则：AIC 选定 0 阶，BIC 选定 0 阶；最终 VAR(0)，AIC=-0.5003, BIC=-0.4663, 有效样本量=191。稳定性：最大特征根模=0.0000，模型稳定。Granger 检验：国债收益率变化→股票收益 F=0.00, p=1.0000；股票收益→国债收益率变化 F=0.00, p=1.0000。残差 Ljung-Box(5)：股票 p=0.7708，国债 p=0.3070。概念澄清：Granger 因果检验的是加入 x 的滞后项能否改善对 y 的预测，不代表时间先后或经济结构因果；不能拒绝原假设只说明无证据表明存在线性预测关系，不等于两者无关，不得表述为“国债收益率导致股价变化”。若模型为 VAR(0) 或特征根模大于 1，则不能解释 IRF/FEVD。

关键指标（结构化结果）：
sample_size：191
sample_start：2010-02
sample_end：2025-12
adf_stat_stock：-12.6656
adf_p_stock：1.27675e-23
adf_lag_stock：0
adf_nobs_stock：190
adf_stat_bond：-8.08181
adf_p_bond：1.45463e-12
adf_lag_bond：1
adf_nobs_bond：189
aic_selected_lag：0
bic_selected_lag：0
var_lag：0
var_aic：-0.500338
var_bic：-0.466282
var_nobs：191
max_root_mod：0
is_stable：是
granger_bond_to_stock_f：0
granger_bond_to_stock_p：1
granger_stock_to_bond_f：0
granger_stock_to_bond_p：1
lb_stock_p：0.770819
lb_bond_p：0.307025
corr_stock_bond：0.207619
mean_stock：0.384988
std_stock：6.2709
mean_bond：-0.00907173
std_bond：0.126277
beta_const_stock_ret：0.384988
se_beta_const_stock_ret：0.453746
t_beta_const_stock_ret：0.848466
p_beta_const_stock_ret：0.396178
beta_const_bond_chg：-0.00907173
se_beta_const_bond_chg：0.00913707
t_beta_const_bond_chg：-0.992849
p_beta_const_bond_chg：0.320784

## 校验失败项

- [partial] 规则核对：输出要素：与课程框架对照：未与课程框架对照 必需要素未完整给出，按第九章不得宣布完成
- [unverifiable] 题目是否点名指标：题目没有点名具体指标，A12 不擅自补充要求 没有显式指标要求，只能检查执行结果与数据一致性