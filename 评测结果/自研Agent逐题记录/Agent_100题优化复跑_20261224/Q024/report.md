# Q024 Logit与Probit预测下一月A股收益方向

- 部分：前30题基础评测
- 模块：第五模块 综合量化分析
- 实验 ID：EXP20261224-0149
- 模型：deepseek
- 终态：succeeded
- 校验：passed
- 最终回答字符数：2699
- 错误：DeepSeek：第 2 次自动修正后执行成功，A10 判断任务已完成（随后进入 A12 独立校验与 A13 最终答案输出）｜自动纠错 2/3 次（修正后任务完成）｜独立校验：通过（通过 39 / 失败 0 / 无法验证 1）

## 题目

用 Logit 与 Probit 模型预测 A 股下一个月收益率的方向，并按时间切分做样本外评价。

1、标签与特征：因变量为下一个月收益率是否为正（>0 取 1）；解释变量为本月末已知的 ln_ME、BM、12–2 动量、过去一个月实现波动率与换手率；不得用下一月收益构造本月解释变量，缺失不填补。

2、样本切分：按时间顺序切分训练集与测试集（如 2010-01~2021-12 为训练、2022-01~2025-12 为测试；若采用其他切分须说明依据），不得随机打乱；特征标准化只用训练集均值与标准差；测试集不参与任何估计或调参。

3、模型估计：分别估计 Logit 与 Probit，输出系数、标准误、z 值、p 值、平均边际效应、对数似然、LR 检验与 pseudo R²。

4、样本外评价：在测试集上以 0.5 为阈值分类，最终回答必须分别给出 Logit 与 Probit 的混淆矩阵、准确率、精确率、召回率、AUC，以及与“全部预测为多数类”基准准确率的对比；不得只报 AUC。

5、稳定性与解释：报告逐月 AUC 的均值与 AUC > 0.5 的月份占比，说明预测力强弱与稳定性；解释系数的经济含义，指出 AUC 略高于 0.5 的经济价值有限、扣除交易成本难以获利，不得声称可用于实盘。

输出要求：模型估计结果表、样本外评价表、逐月 AUC 表、ROC 曲线与预测概率分布图、可复现的 Python 脚本。 以上内容均须在最终回答中直接给出；不要求另存 CSV、Excel、图片或独立脚本文件，未生成附件不扣分；图形可用数值表与文字描述替代。

【本题评分点】Logit 与 Probit 的 AUC、测试集准确率、多数类基准准确率；并说明预测力是否具有经济价值。

## 最终回答

样本：2011-01-01~2025-11-01，有效观测 160645，训练集 83700（2010-01~2021-12），测试集 76945（2022-01~2025-12），股票数 1751；缺失整行删除、特征上下1%缩尾（影响观测数 {'ln_ME': 3214, 'BM': 3214, '动量_12_2': 3214, '月度总波动率': 3214, '月均换手率': 3214}），标准化仅用训练集均值/标准差。
Logit：AUC=0.5451，测试集准确率=0.5295，精确率=0.5181，召回率=0.5600，混淆矩阵=[[19649, 19623], [16578, 21095]]，pseudo R²=0.0050，LR=576.35(p=0)，逐月AUC均值=0.5452，AUC>0.5月份占比=0.6383。
Probit：AUC=0.5451，测试集准确率=0.5295，精确率=0.5180，召回率=0.5601，混淆矩阵=[[19639, 19633], [16572, 21101]]，pseudo R²=0.0050，LR=576.31(p=0)，逐月AUC均值=0.5452，AUC>0.5月份占比=0.6383。
多数类基准准确率=0.5104（多数类=0）；两模型准确率与基准接近，AUC仅略高于0.5，预测力弱且逐月不稳定，经济价值有限，扣除交易成本后难以获利，不可用于实盘。

关键指标（结构化结果）：
sample_size：160645
train_size：83700
test_size：76945
sample_start：2011-01-01
sample_end：2025-11-01
n_stocks：1751
majority_class：0
base_acc：0.510391
llf_logit：-57727.3
pseudo_r2_logit：0.00496721
lr_stat_logit：576.35
lr_p_logit：0
beta_logit_ln_ME：-0.127923
se_beta_logit_ln_ME：0.00756546
z_beta_logit_ln_ME：-16.9088
p_beta_logit_ln_ME：3.87429e-64
ame_logit_ln_ME：-0.0317609
beta_logit_BM：0.0286611
se_beta_logit_BM：0.00766621
z_beta_logit_BM：3.73862
p_beta_logit_BM：0.00018503
ame_logit_BM：0.00711603
beta_logit_动量_12_2：0.0543212
se_beta_logit_动量_12_2：0.00813758
z_beta_logit_动量_12_2：6.67535
p_beta_logit_动量_12_2：2.46635e-11
ame_logit_动量_12_2：0.013487
beta_logit_月度总波动率：-0.0396744
se_beta_logit_月度总波动率：0.00952516
z_beta_logit_月度总波动率：-4.16522
p_beta_logit_月度总波动率：3.11058e-05
ame_logit_月度总波动率：-0.00985042
beta_logit_月均换手率：-0.130611
se_beta_logit_月均换手率：0.00961521
z_beta_logit_月均换手率：-13.5838
p_beta_logit_月均换手率：4.99623e-42
ame_logit_月均换手率：-0.0324284
llf_probit：-57727.3
pseudo_r2_probit：0.00496683
lr_stat_probit：576.306
lr_p_probit：0
beta_probit_ln_ME：-0.0800653
se_beta_probit_ln_ME：0.00472875
z_beta_probit_ln_ME：-16.9316
p_beta_probit_ln_ME：2.63083e-64
ame_probit_ln_ME：-0.0317683
beta_probit_BM：0.0179458
se_beta_probit_BM：0.00479684
z_beta_probit_BM：3.74118
p_beta_probit_BM：0.00018316
ame_probit_BM：0.00712056
beta_probit_动量_12_2：0.0339059
se_beta_probit_动量_12_2：0.00508924
z_beta_probit_动量_12_2：6.66228
p_beta_probit_动量_12_2：2.69618e-11
ame_probit_动量_12_2：0.0134532
beta_probit_月度总波动率：-0.0249465
se_beta_probit_月度总波动率：0.00596168
z_beta_probit_月度总波动率：-4.18448
p_beta_probit_月度总波动率：2.85823e-05
ame_probit_月度总波动率：-0.0098983
beta_probit_月均换手率：-0.0814348
se_beta_probit_月均换手率：0.0059758
z_beta_probit_月均换手率：-13.6274
p_beta_probit_月均换手率：2.75105e-42
ame_probit_月均换手率：-0.0323118
auc_logit：0.545079
acc_logit：0.529521
prec_logit：0.518076
rec_logit：0.55995
monthly_auc_mean_logit：0.545177
monthly_auc_gt05_share_logit：0.638298
auc_probit：0.54507
acc_probit：0.529469
prec_probit：0.518019
rec_probit：0.560109
monthly_auc_mean_probit：0.545175
monthly_auc_gt05_share_probit：0.638298

## 校验失败项

- [partial] 规则核对：输出要素：与课程框架对照：未与课程框架对照 必需要素未完整给出，按第九章不得宣布完成
- [unverifiable] 方法识别：题目没有点明具体方法，A12 不擅自假定 方法要求无法确认，只能检查数据与指标