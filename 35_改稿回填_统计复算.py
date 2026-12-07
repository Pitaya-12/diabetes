# -*- coding: utf-8 -*-
"""
35_改稿回填_统计复算.py — 改稿回填所需纯统计量复算（2026-12-05）
不拟合任何模型、不新增实验；仅对 results_leakfix_1205/ 已保存的测试预测做统计：
  ① 七模型 Brier 95% CI（2000 次 bootstrap，种子 42）
  ② 主模型（Stacking）在阈值 0.01/0.10/0.20/0.30/0.35 的 DCA 净获益
     （公式与 31 号一致：prob > t；treat-all 取 max(0, …)）
  ③ 重复值敏感性过滤组训练/测试样本量与阳性数——按 32 号数据管线确定性重放
     （固定规则→去重→>20 次掩码→种子42 划分→训练侧 IQR/中位数；不拟合模型），
     并与存档 n_train/n_test/n_test_pos 交叉验证，不一致则该字段写 未计算
  ④ 折内/外层 LASSO 特征数核对
输出 results_leakfix_1205/复算统计量.csv
"""
import os, sys, io, time
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)
OUT = 'results_leakfix_1205'
sys.path.insert(0, BASE)
from 工具函数 import brier_with_bootstrap_ci
from 无泄漏预处理 import load_puc, fit_preprocessor, apply_preprocessor, split_fixed

rows = []
def add(section, item, value, note=''):
    rows.append({'section': section, 'item': item, 'value': value, 'note': note})

y = np.load(os.path.join(OUT, 'y_test.npy'))
import pickle
probs = pickle.load(open(os.path.join(OUT, 'all_probs.pkl'), 'rb'))
t2 = pd.read_csv(os.path.join(OUT, 'table2_puc_full.csv'))

# ---- ① Brier 95% CI（七模型） ----
print('== Brier bootstrap CI ==')
for m, prob in probs.items():
    br = brier_with_bootstrap_ci(y, np.asarray(prob).ravel(), n_boot=2000, seed=42)
    add('Brier CI', m, '%.4f (%.4f–%.4f)' % (br['brier'], br['ci_low'], br['ci_high']),
        '2000 bootstrap, seed 42, 测试集 n=%d' % len(y))
    print('  %-9s %.4f (%.4f–%.4f)' % (m, br['brier'], br['ci_low'], br['ci_high']))

# ---- ② DCA 净获益指定阈值（主模型 Stacking = best_prob） ----
best = np.load(os.path.join(OUT, 'best_prob.npy'))
prev = float(y.mean())
n = len(y)
print('== DCA net benefit (Stacking, n=%d, prev=%.4f) ==' % (n, prev))
for t in [0.01, 0.10, 0.20, 0.30, 0.35]:
    yp = (best > t).astype(int)
    tp = int(((yp == 1) & (y == 1)).sum()); fp = int(((yp == 1) & (y == 0)).sum())
    nb = tp / n - fp / n * (t / (1 - t))
    nb_all = max(0.0, prev - t / (1 - t) * (1 - prev))
    add('DCA', '阈值 %.2f' % t,
        'model %.4f | treat-all %.4f | treat-none 0' % (nb, nb_all),
        '公式 prob>t：TP=%d FP=%d' % (tp, fp))
    print('  thr %.2f  model %.4f  treat-all %.4f' % (t, nb, nb_all))

# ---- ③ 过滤组样本量/阳性数（确定性重放，不拟合模型） ----
print('== 过滤组样本数确定性重放 ==')
SUSPICIOUS_MIN = 20
df, _ = load_puc()
df0 = df.drop_duplicates().reset_index(drop=True)
mask = df0['FPG'].isin(df0['FPG'].value_counts()[lambda s: s > SUSPICIOUS_MIN].index) | \
       df0['BMI'].isin(df0['BMI'].value_counts()[lambda s: s > SUSPICIOUS_MIN].index)
flag_n, flag_pct = int(mask.sum()), 100 * mask.mean()
filt = df0[~mask].reset_index(drop=True)
tr, te = split_fixed(filt)
prep = fit_preprocessor(tr)
tr_c, _, _ = apply_preprocessor(tr, prep, 'train')
te_c, _, _ = apply_preprocessor(te, prep, 'test')
arch = pd.read_csv(os.path.join(OUT, 'credibility_sensitivity.csv'))
arc = arch[arch['experiment'].str.contains('suspicious')].iloc[0]
ok = (len(tr_c) == int(arc['n_train']) and len(te_c) == int(arc['n_test'])
      and int(te_c['Diabetes'].sum()) == int(arc['n_test_pos']))
tag = '交叉验证通过' if ok else '与存档不一致→未计算'
add('重复值敏感性-样本流', '被标记记录数(>20次规则)', '%d (%.1f%%)' % (flag_n, flag_pct),
    'FPG 或 BMI 取值出现>20 次；分母 %d' % len(df0))
add('重复值敏感性-样本流', '过滤组训练集', '%d（阳性 %d）' % (len(tr_c), int(tr_c['Diabetes'].sum())) if ok else '未计算',
    '确定性重放（种子42+训练侧IQR/中位数），%s' % tag)
add('重复值敏感性-样本流', '过滤组测试集', '%d（阳性 %d）' % (len(te_c), int(te_c['Diabetes'].sum())) if ok else '未计算',
    '同上；存档 n_test=%d 阳性=%d' % (int(arc['n_test']), int(arc['n_test_pos'])))
print('  标记 %d (%.1f%%) | 过滤后 %d | train %d(阳%d) test %d(阳%d) | %s'
      % (flag_n, flag_pct, len(filt), len(tr_c), int(tr_c['Diabetes'].sum()),
         len(te_c), int(te_c['Diabetes'].sum()), tag))

# ---- ④ LASSO 特征数核对 ----
ff = pd.read_csv(os.path.join(OUT, 'oof_fold_features_PUC.csv'))
ns = ff.groupby('fold')['selected'].sum().astype(int)
las = pd.read_csv(os.path.join(OUT, 'lasso_coefficients.csv'))
n_outer = int((las['coef'].abs() > 0.001).sum())
add('LASSO核对', '折内保留特征数', ', '.join('fold%d=%d' % (k, v) for k, v in ns.items()), '候选 25')
add('LASSO核对', '外层训练集保留特征数', '%d/25' % n_outer, '主分析 LASSO |coef|>0.001')

pd.DataFrame(rows).to_csv(os.path.join(OUT, '复算统计量.csv'),
                          index=False, encoding='utf-8-sig')
print('\n已保存 %s/复算统计量.csv' % OUT)
