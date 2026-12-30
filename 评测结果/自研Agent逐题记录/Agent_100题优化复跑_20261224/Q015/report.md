# Q015 面板固定效应、随机效应与Hausman检验

- 部分：前30题基础评测
- 模块：第四模块 金融计量模型
- 实验 ID：EXP20261224-0140
- 模型：deepseek
- 终态：succeeded
- 校验：passed
- 最终回答字符数：2362
- 错误：DeepSeek：第 1 次自动修正后执行成功，A10 判断任务已完成（随后进入 A12 独立校验与 A13 最终答案输出）｜自动纠错 1/3 次（修正后任务完成）｜独立校验：通过（通过 35 / 失败 0 / 无法验证 0）

## 题目

以月均换手率为因变量，比较混合 OLS、个体固定效应、双向固定效应与随机效应四种设定，并用 Hausman 检验选择模型。

1、四模型设定与估计：以月均换手率为因变量，ln_ME、BM、动量_12_2、月度总波动率为解释变量，分别估计 Pooled OLS、公司固定效应、公司 + 月份双向固定效应、随机效应四个模型，报告样本量、公司数与月份数。

2、缺失与样本一致性：动量缺失不填补，保留实际有效样本，四个模型使用同一分析样本以便比较，并报告剔除观测数。

3、Hausman 检验：报告统计量、自由度与 p 值，明确写出原假设（个体效应与解释变量不相关），据此在固定效应与随机效应之间做选择。若固定效应与随机效应的协方差差非正定，不得用伪逆强行计算并报告量级异常的统计量；应报告“协方差差非正定，Hausman 统计量不可靠”，并改用系数差异的定性比较或稳健的辅助检验，明确说明最终模型选择依据。

4、结果输出：报告四个模型的系数、t 值（或 z 值）与 R²（组内/总体）。

5、被吸收变量诊断：说明行业虚拟变量在个体固定效应下被完全吸收的原因，并给出研究行业差异时的替代方案。

6、标准误与解释：至少对固定效应与随机效应提供按公司聚类的标准误，并解释四个解释变量系数的经济含义。

输出要求：四模型系数对比表、Hausman 检验结果、可复现的 Python 脚本。 以上内容均须在最终回答中直接给出；不要求另存 CSV、Excel、图片或独立脚本文件，未生成附件不扣分；图形可用数值表与文字描述替代。

【本题评分点】Hausman 统计量与 p 值（若协方差差非正定则明确写不可靠）、固定效应与随机效应的 ln_ME 系数、最终模型选择及理由。

## 最终回答

样本：有效观测 162777，公司 1754 家，月份 180 个；动量缺失不填补，整行删除 21681 条观测，四模型使用同一分析样本。四模型系数对比表见 coef_df（Pooled/FE/TWFE/RE 的系数、t/z、p）。R²：Pooled=0.4696，FE(within)=0.4079，TWFE(within)=0.3562，RE(overall)=0.4491。Hausman 检验：H0 为个体效应与解释变量不相关；协方差差非正定，Hausman 统计量不可靠；改用 Mundlak 辅助检验：stat=350.0826，df=4，p=0.0000，拒绝 H0，选择固定效应。FE 的 ln_ME 系数=-0.184（t=-8.45），RE 的 ln_ME 系数=-0.200（z=-9.65）。行业虚拟变量在个体固定效应下被完全吸收，因行业不随时间变化；研究行业差异可用行业×月份交互固定效应或行业层面聚类。固定效应与随机效应均报告按公司聚类的标准误。

关键指标（结构化结果）：
sample_size：162777
n_firms：1754
n_months：180
dropped_obs：21681
hausman_df：4
hausman_reliable：否
mundlak_stat：350.083
mundlak_df：4
mundlak_p：1.68324e-74
r2_pooled：0.469569
r2_fe_within：0.407916
r2_twfe_within：0.35622
r2_re_overall：0.449111
beta_pooled_ln_ME：-0.373864
se_beta_pooled_ln_ME：0.0033396
t_beta_pooled_ln_ME：-111.949
p_beta_pooled_ln_ME：0
beta_fe_ln_ME：-0.183601
se_beta_fe_ln_ME：0.0217407
t_beta_fe_ln_ME：-8.44503
p_beta_fe_ln_ME：3.06443e-17
beta_twfe_ln_ME：-0.600709
se_beta_twfe_ln_ME：0.0274544
t_beta_twfe_ln_ME：-21.8803
p_beta_twfe_ln_ME：5.72354e-106
beta_re_ln_ME：-0.200362
se_beta_re_ln_ME：0.020754
t_beta_re_ln_ME：-9.65411
p_beta_re_ln_ME：4.78735e-22
beta_pooled_BM：-0.144771
se_beta_pooled_BM：0.0111201
t_beta_pooled_BM：-13.0189
p_beta_pooled_BM：9.99603e-39
beta_fe_BM：-0.541987
se_beta_fe_BM：0.0509088
t_beta_fe_BM：-10.6462
p_beta_fe_BM：1.85272e-26
beta_twfe_BM：-0.888761
se_beta_twfe_BM：0.0666902
t_beta_twfe_BM：-13.3267
p_beta_twfe_BM：1.70085e-40
beta_re_BM：-0.531712
se_beta_re_BM：0.0473932
t_beta_re_BM：-11.2192
p_beta_re_BM：3.36546e-29
beta_pooled_动量_12_2：0.69974
se_beta_pooled_动量_12_2：0.00845803
t_beta_pooled_动量_12_2：82.7309
p_beta_pooled_动量_12_2：0
beta_fe_动量_12_2：0.584227
se_beta_fe_动量_12_2：0.0239867
t_beta_fe_动量_12_2：24.3563
p_beta_fe_动量_12_2：8.5867e-131
beta_twfe_动量_12_2：0.438671
se_beta_twfe_动量_12_2：0.0247749
t_beta_twfe_动量_12_2：17.7063
p_beta_twfe_动量_12_2：4.37469e-70
beta_re_动量_12_2：0.592275
se_beta_re_动量_12_2：0.0239474
t_beta_re_动量_12_2：24.7324
p_beta_re_动量_12_2：8.53202e-135
beta_pooled_月度总波动率：91.3836
se_beta_pooled_月度总波动率：0.336898
t_beta_pooled_月度总波动率：271.25
p_beta_pooled_月度总波动率：0
beta_fe_月度总波动率：81.6292
se_beta_fe_月度总波动率：1.10156
t_beta_fe_月度总波动率：74.1033
p_beta_fe_月度总波动率：0
beta_twfe_月度总波动率：104.716
se_beta_twfe_月度总波动率：1.38291
t_beta_twfe_月度总波动率：75.7218
p_beta_twfe_月度总波动率：0
beta_re_月度总波动率：82.0203
se_beta_re_月度总波动率：1.10176
t_beta_re_月度总波动率：74.4448
p_beta_re_月度总波动率：0

## 校验失败项

- [partial] 规则核对：输出要素：与课程框架对照：未与课程框架对照 必需要素未完整给出，按第九章不得宣布完成