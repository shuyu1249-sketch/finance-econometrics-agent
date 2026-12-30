# -*- coding: utf-8 -*-
"""
Q020 A股多资产收益率PCA降维与解释方差
8 只 A 股股票 ETF（与本题库 Q003 资产池一致：510050/510180/510300/510500/510880/512010/512880/515790）
共同月份对齐 → z-score 标准化 → 相关矩阵 eigh 特征分解
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q020"

# 8 只 A 股股票 ETF（不含黄金 ETF、恒生中国企业 ETF 等非 A 股股票资产）
ETFS = {
    "华夏上证50ETF": "510050",
    "华安上证180ETF": "510180",
    "华泰柏瑞沪深300ETF": "510300",
    "南方中证500ETF": "510500",
    "华泰柏瑞红利ETF": "510880",
    "易方达沪深300医药卫生ETF": "512010",
    "国泰中证全指证券公司ETF": "512880",
    "华泰柏瑞中证光伏产业ETF": "515790",
}

d = pd.read_csv(ROOT + r"\01_共享数据\D02_ETF月度收益.csv", encoding="utf-8-sig")
d["月份"] = d["月份"].astype(str)
d = d.set_index("月份")[list(ETFS)].sort_index()

# ---------- 1. 共同月份对齐 ----------
cov_cnt = d.dropna()
print("各 ETF 首末月份与样本量:")
for c in d.columns:
    s = d[c].dropna()
    print(f"  {c}({ETFS[c]}): {s.index.min()} ~ {s.index.max()}, {len(s)} 个月")
print(f"\n共同月份样本: {len(cov_cnt)} 个月, {cov_cnt.index.min()} ~ {cov_cnt.index.max()}")
loss = pd.DataFrame({c: [d[c].dropna().shape[0] - len(cov_cnt)] for c in d.columns}).T
loss.columns = ["因对齐损失的月份数"]
print(loss.to_string())
R = cov_cnt  # 60 × 8
n, p = R.shape

# 各 ETF 年化波动率（佐证"不标准化会让高波动 ETF 主导第一主成分"）
vol_desc = (R.std(ddof=1) * np.sqrt(12)).sort_values(ascending=False)
print("\n共同样本内各 ETF 年化波动率(降序):\n", vol_desc.round(4).to_string())
vol_desc.to_csv(OUT + r"\各ETF年化波动率.csv", encoding="utf-8-sig")

# ---------- 2. 标准化与特征分解 ----------
Z = (R - R.mean()) / R.std(ddof=1)          # z-score 标准化
C = np.corrcoef(Z.values, rowvar=False)      # 相关矩阵（= Z'Z/(n-1)）
C = (C + C.T) / 2                            # 强制对称
eigvals, eigvecs = np.linalg.eigh(C)          # 对称矩阵 eigh
order = np.argsort(eigvals)[::-1]
eigvals = eigvals[order]
eigvecs = eigvecs[:, order]                   # 列=PC，按特征值降序
# 符号规约：每列乘以 ±1，使绝对值最大的载荷为正（特征向量符号整体可翻转，不影响任何统计性质）
for k in range(p):
    j = np.argmax(np.abs(eigvecs[:, k]))
    if eigvecs[j, k] < 0:
        eigvecs[:, k] = -eigvecs[:, k]
corr_df = pd.DataFrame(C, index=list(ETFS), columns=list(ETFS))
corr_df.to_csv(OUT + r"\相关矩阵.csv", encoding="utf-8-sig")
print("\n相关矩阵:\n", corr_df.round(4).to_string())

# ---------- 3. 特征值与解释比例 ----------
ev = pd.DataFrame({
    "主成分": [f"PC{i+1}" for i in range(p)],
    "特征值": eigvals,
    "解释比例": eigvals / p,
    "累计解释比例": np.cumsum(eigvals) / p,
    "Kaiser准则(特征值>1)": eigvals > 1,
})
ev.to_csv(OUT + r"\特征值表.csv", index=False, encoding="utf-8-sig")
print("\n", ev.to_string(index=False))
n80 = int((ev["累计解释比例"] < 0.80).sum()) + 1
n_kaiser = int((eigvals > 1).sum())
print(f"\n累计解释比例达到 80% 需要 {n80} 个主成分；Kaiser 准则(特征值>1)保留 {n_kaiser} 个")

# ---------- 4. 载荷矩阵 ----------
loadings = pd.DataFrame(eigvecs, index=list(ETFS), columns=[f"PC{i+1}" for i in range(p)])
# 变量与 PC 的相关系数 = v_ik * sqrt(lambda_k)
pc_var_corr = loadings * np.sqrt(eigvals)[None, :]
load_out = loadings.copy()
load_out["代码"] = [ETFS[c] for c in load_out.index]
load_out["PC1与变量相关"] = pc_var_corr["PC1"]
load_out["PC2与变量相关"] = pc_var_corr["PC2"]
load_out["PC1符号"] = np.sign(load_out["PC1"])
load_out["PC2符号"] = np.sign(load_out["PC2"])
load_out.to_csv(OUT + r"\载荷矩阵.csv", encoding="utf-8-sig")
print("\nPC1/PC2 载荷（特征向量分量）:\n", loadings[["PC1", "PC2"]].round(4).to_string())
print("\n与相关系数口径:\n", pc_var_corr[["PC1", "PC2"]].round(4).to_string())
print("\nPC1 载荷绝对值最大:", loadings["PC1"].abs().idxmax(),
      f"({loadings.loc[loadings['PC1'].abs().idxmax(), 'PC1']:.4f})")
print("PC2 载荷绝对值最大:", loadings["PC2"].abs().idxmax(),
      f"({loadings.loc[loadings['PC2'].abs().idxmax(), 'PC2']:.4f})")

# ---------- 5. PC 得分与图形 ----------
scores = pd.DataFrame(Z.values @ eigvecs, index=R.index, columns=[f"PC{i+1}" for i in range(p)])
scores.to_csv(OUT + r"\主成分得分.csv", encoding="utf-8-sig")
xt = pd.to_datetime(pd.Index(R.index) + "-01")

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(xt, scores["PC1"], lw=1.4, color="#1f77b4")
ax.axhline(0, color="gray", lw=0.8)
ax.fill_between(xt, scores["PC1"], 0, where=scores["PC1"] > 0, alpha=0.15, color="#1f77b4")
ax.set_xlabel("月份")
ax.set_ylabel("PC1 得分（载荷均正：得分高=普涨，市场因子方向）")
ax.set_title(f"Q020 PC1 得分时间序列（解释比例 {eigvals[0]/p:.1%}，符号规约后为市场因子方向）")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT + r"\PC1得分时间序列图.png", dpi=150)
plt.close(fig)

fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(range(1, p + 1), eigvals, marker="o", lw=1.5, color="#1f77b4", label="特征值")
ax1.axhline(1.0, color="red", ls="--", lw=1, label="Kaiser 准则: 特征值=1")
ax1.set_xlabel("主成分序号")
ax1.set_ylabel("特征值")
ax2 = ax1.twinx()
ax2.plot(range(1, p + 1), np.cumsum(eigvals) / p, marker="s", lw=1.5, color="#2ca02c", label="累计解释比例")
ax2.axhline(0.80, color="gray", ls=":", lw=1, label="累计 80%")
ax2.set_ylabel("累计解释比例")
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="center right", fontsize=9)
ax1.set_xticks(range(1, p + 1))
ax1.set_title("Q020 碎石图：特征值与累计解释比例")
plt.tight_layout()
plt.savefig(OUT + r"\碎石图.png", dpi=150)
plt.close(fig)

# 载荷热图（补充）
fig, ax = plt.subplots(figsize=(8, 5))
im = ax.imshow(loadings.iloc[:, :4].values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(4))
ax.set_xticklabels(loadings.columns[:4])
ax.set_yticks(range(len(loadings)))
ax.set_yticklabels(loadings.index, fontsize=9)
for i in range(loadings.shape[0]):
    for j in range(4):
        ax.text(j, i, f"{loadings.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax)
ax.set_title("载荷矩阵热图（PC1–PC4）")
plt.tight_layout()
plt.savefig(OUT + r"\载荷热图.png", dpi=150)
plt.close(fig)

print("\nQ020 完成。")
