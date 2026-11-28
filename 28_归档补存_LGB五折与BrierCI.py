# -*- coding: utf-8 -*-
"""
28_归档补存_LGB五折与BrierCI.py — 归档补存（不产生新数字，只存档既有数字）
============================================================
背景（2026-11-28 复核意见）：
  (1) §3.6.1 的 LightGBM 五折对照（mean AUC 0.958, SD 0.005）原先只 print
      在 2_中国数据建模.py 第 12 节控制台，未存任何文件；本脚本按原代码
      逐行同口径重算并存为 results_extra/R3b_lgb_5split_stability.csv。
      —— 复刻自 2_中国数据建模.py 第 12 节（写死超参 LGBM：
         n_estimators=100, max_depth=7, class_weight='balanced',
         random_state=42；特征=add_features 全 25 个，不做 LASSO/网格搜索，
         与 Voting 五折（R3，完整管线）口径不同，故单独存档、不混表）。
  (2) PUC Voting 的 Brier 95% CI（0.0586–0.0765）原先只由
      工具函数.plot_calibration_curve 控制台输出，未存文件；本脚本用
      results_china/y_test.npy + best_prob.npy（均为归档文件）经
      工具函数.brier_with_bootstrap_ci（n_boot=2000, seed=42）重算并存为
      results_extra/R9_puc_brier_ci.csv。
本脚本只读归档文件，只新增上述两个 CSV，不改动任何既有输出。
"""
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from 工具函数 import brier_with_bootstrap_ci

SEED = 42
os.makedirs('results_extra', exist_ok=True)


# ---------- (1) LGB 五折对照（复刻 2 号第 12 节，逐行同口径） ----------
def add_features(X):
    """在原始特征基础上构造 8 个新特征（与 2_中国数据建模.py 完全一致）"""
    X = X.copy()
    X['Glucose_BMI'] = X['FPG'] * X['BMI'] / 100
    X['Age_Gender'] = X['Age'] * X['Gender'] / 10
    X['SBP_DBP_Ratio'] = X['SBP'] / (X['DBP'] + 1)
    X['BMI_Age'] = X['BMI'] * X['Age'] / 100
    X['HDL_LDL_Ratio'] = X['HDL'] / (X['LDL'] + 1)
    X['Metabolic_Risk'] = ((X['FPG'] > 5.6).astype(int) * 2 +
                           (X['BMI'] > 28).astype(int) * 2 +
                           (X['SBP'] > 130).astype(int) +
                           (X['Age'] > 50).astype(int))
    X['Chol_Log'] = np.log1p(X['Chol'])
    X['Tri_Log'] = np.log1p(X['Tri'])
    return X


print('== (1) LGB 五折对照 ==')
df = pd.read_csv('chinese_clean.csv')          # = 2 号质控后数据（build_clean.py 可重建）
X_all_fe = add_features(df.drop('Diabetes', axis=1))
y_all = df['Diabetes']

rows = []
for s in [0, 1, 2, 3, 4]:
    Xtr, Xte, ytr, yte = train_test_split(X_all_fe, y_all, test_size=0.3,
                                          random_state=s, stratify=y_all)
    m = lgb.LGBMClassifier(n_estimators=100, max_depth=7, random_state=SEED,
                           verbose=-1, class_weight='balanced')
    m.fit(Xtr, ytr)
    auc = roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
    rows.append({'seed': s, 'n_train': len(Xtr), 'n_test': len(Xte),
                 'test_AUC': round(auc, 4)})
    print(f'  seed={s}  test AUC={auc:.4f}')

out = pd.DataFrame(rows)
aucs = out['test_AUC'].values
summary = pd.DataFrame([
    {'seed': 'mean±SD (ddof=1)', 'n_train': '', 'n_test': '',
     'test_AUC': f'{aucs.mean():.4f} ± {aucs.std(ddof=1):.4f}'},
    {'seed': 'mean±SD (ddof=0, 2号 print 口径)', 'n_train': '', 'n_test': '',
     'test_AUC': f'{aucs.mean():.4f} ± {aucs.std():.4f}'},
    {'seed': 'min~max', 'n_train': '', 'n_test': '',
     'test_AUC': f'{aucs.min():.4f} ~ {aucs.max():.4f}'},
])
out = pd.concat([out, summary], ignore_index=True)
out.to_csv('results_extra/R3b_lgb_5split_stability.csv', index=False,
           encoding='utf-8-sig')
print(f"  LGB 五折: {aucs.mean():.3f} ± {aucs.std():.3f}  "
      f"[期望 0.958 ± 0.005]  -> {'一致' if abs(aucs.mean()-0.958) < 0.001 and abs(aucs.std()-0.005) < 0.001 else '不一致!!'}")
print('  已保存: results_extra/R3b_lgb_5split_stability.csv')

# ---------- (2) PUC Voting Brier 95% CI ----------
print('== (2) PUC Voting Brier 95% CI ==')
y_test = np.load('results_china/y_test.npy')
best_prob = np.load('results_china/best_prob.npy')
res = brier_with_bootstrap_ci(y_test, best_prob, n_boot=2000, seed=SEED)
pd.DataFrame([{'model': 'Voting', 'n_test': len(y_test), 'n_boot': 2000,
               'seed': SEED, 'Brier': res['brier'],
               'CI_low': res['ci_low'], 'CI_high': res['ci_high']}]) \
  .to_csv('results_extra/R9_puc_brier_ci.csv', index=False, encoding='utf-8-sig')
print(f"  Brier={res['brier']:.4f}  95% CI [{res['ci_low']:.4f}, {res['ci_high']:.4f}]"
      f"  [期望 0.0675 (0.0586-0.0765)]")
print('  已保存: results_extra/R9_puc_brier_ci.csv')
