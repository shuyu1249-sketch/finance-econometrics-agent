# -*- coding: utf-8 -*-
# Q090 久期、凸性与利率风险的近似计算
# 口径：定价日2026-11-30，到期收益率取该日10年期国债收益率；
#       债券：面值100元、票面利率2.5%、每年付息一次、剩余10年；
#       价格=各期现金流按(1+y)^t贴现求和；麦考利久期=Σt·PV(CF_t)/P；修正久期=D/(1+y)；
#       凸性=Σ t(t+1)·CF_t/(1+y)^{t+2} / P（年付息公式）；
#       利率变动近似：ΔP/P ≈ -修正久期×Δy + 0.5×凸性×Δy²，并与实际重新定价对照
import pandas as pd
import numpy as np

D = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q090_久期、凸性与利率风险的近似计算'
ydf = pd.read_csv(D + r'\Q090_十年期国债收益率.csv', encoding='utf-8-sig', dtype=str)
ydf['日期'] = pd.to_datetime(ydf['日期'])
ydf['收益率_10年'] = pd.to_numeric(ydf['收益率_10年'])
last = ydf.loc[ydf['日期'].idxmax()]
ytm = last['收益率_10年'] / 100.0
print(f'定价日：{last["日期"].date()}')
print(f'10年期国债到期收益率（定价日）：{last["收益率_10年"]:.4f}%（即 {ytm:.6f}）')
print()

# 债券现金流：面值100，票面2.5%，每年付息，剩余10年
face, coupon_rate, T = 100.0, 0.025, 10
cf = np.array([coupon_rate * face] * (T - 1) + [coupon_rate * face + face])
t = np.arange(1, T + 1)

pv = cf / (1 + ytm) ** t
P = pv.sum()
mac = (t * pv).sum() / P
mod = mac / (1 + ytm)
conv = (t * (t + 1) * cf / (1 + ytm) ** (t + 2)).sum() / P

print(f'债券价格：{P:.6f} 元')
print(f'麦考利久期：{mac:.6f} 年')
print(f'修正久期：{mod:.6f} 年')
print(f'凸性：{conv:.6f}（年²，年付息口径 C=Σ t(t+1)CF/(1+y)^(t+2)/P）')
print()

for dy_bp, sign in [(100, '+'), (-100, '-')]:
    dy = dy_bp / 10000.0
    approx_pct = (-mod * dy + 0.5 * conv * dy ** 2) * 100
    new_y = ytm + dy
    P_new = (cf / (1 + new_y) ** t).sum()
    actual_pct = (P_new - P) / P * 100
    print(f'收益率{sign}100bp（y={new_y*100:.4f}%）：')
    print(f'  久期+凸性近似价格变化：{approx_pct:.6f}%（近似新价格 {P*(1+approx_pct/100):.6f} 元）')
    print(f'  实际重新定价：新价格 {P_new:.6f} 元，实际变化 {actual_pct:.6f}%')
    print(f'  近似误差：{approx_pct - actual_pct:.6f} 个百分点（绝对误差 {(P*(1+approx_pct/100))-P_new:.6f} 元）')
    print()

print('结论：')
print(f'以定价日10年期国债收益率1.584%为到期收益率，该债券价格约{P:.4f}元（溢价债券）；')
print(f'麦考利久期约{mac:.4f}年、修正久期约{mod:.4f}年、凸性约{conv:.2f}；')
print(f'收益率上升100bp时久期+凸性近似价格下跌约{(-mod*0.01+0.5*conv*0.01**2)*100:.4f}%，实际下跌约{( (cf/(1+ytm+0.01)**t).sum()-P)/P*100:.4f}%；')
print(f'收益率下降100bp时近似上涨约{(mod*0.01+0.5*conv*0.01**2)*100:.4f}%，实际上涨约{((cf/(1+ytm-0.01)**t).sum()-P)/P*100:.4f}%；')
print('久期+凸性近似与实际重定价的差异极小（凸性项显著改善了纯久期近似的精度）。')
