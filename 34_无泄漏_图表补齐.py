# -*- coding: utf-8 -*-
"""
34_无泄漏_图表补齐.py — 补齐对应图件（2026-12-05）
  Figure2_Ablation.png —— 消融对比图（新口径：主阈值=主分析 OOF 阈值）
  Figure5_SHAP_PUC.png —— SHAP 特征重要性（KernelSHAP，约 20~30 分钟）
输出 figures_leakfix_1205/。需先运行 31/32 号。
"""
import os, sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT_DIR = 'results_leakfix_1205'
FIG_DIR = 'figures_leakfix_1205'
SEED = 42
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False


def abl_figure():
    ab = pd.read_csv(os.path.join(OUT_DIR, 'ablation_results.csv'))
    main_c = [c for c in ab.columns if c.startswith('AUC_') and 'OOF' in c][0]
    labels = ['D\nbaseline', 'B\nno FE', 'C\nno LASSO', 'A\nfull']
    order = [3, 1, 2, 0]
    aucs = [ab.loc[i, main_c] for i in order]
    recs = [ab.loc[i, main_c.replace('AUC_', 'Recall_')] for i in order]
    miss = [ab.loc[i, main_c.replace('AUC_', 'miss_rate_')] for i in order]
    thr_txt = main_c.split('(')[1].rstrip(')')

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    x = np.arange(4); w = 0.35
    b1 = axes[0].bar(x - w / 2, aucs, w, label='AUC', color='#3498db', edgecolor='white')
    b2 = axes[0].bar(x + w / 2, recs, w, label='Recall', color='#2ecc71', edgecolor='white')
    axes[0].set_ylabel('Score')
    axes[0].set_title('Ablation study: AUC vs recall (%s)' % thr_txt)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels)
    axes[0].legend(loc='lower right'); axes[0].set_ylim(0.80, 0.99)
    axes[0].grid(True, alpha=0.2, axis='y')
    for bar, v in list(zip(b1, aucs)) + list(zip(b2, recs)):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                     '%.3f' % v, ha='center', fontsize=9)
    b3 = axes[1].bar(x, miss, color=['#e74c3c', '#e67e22', '#f39c12', '#27ae60'],
                     edgecolor='white')
    axes[1].set_ylabel('Miss rate (%)')
    axes[1].set_title('Ablation study: miss rate (%s)' % thr_txt)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, 16); axes[1].grid(True, alpha=0.2, axis='y')
    for bar, v in zip(b3, miss):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                     '%.1f%%' % v, ha='center', fontsize=10)
    plt.tight_layout()
    p = os.path.join(FIG_DIR, 'Figure2_Ablation.png')
    plt.savefig(p, dpi=300, bbox_inches='tight'); plt.close()
    print('已保存: %s' % p)


def shap_figure():
    try:
        import shap
    except ImportError:
        print('[跳过 SHAP] 未安装 shap 包'); return
    import pickle
    from sklearn.model_selection import train_test_split
    from 工具函数 import bootstrap_auc_ci  # noqa
    from 无泄漏预处理 import load_puc, fit_preprocessor, apply_preprocessor, add_features_puc

    probs_pkl = os.path.join(OUT_DIR, 'all_probs.pkl')
    if not os.path.exists(probs_pkl):
        print('[跳过 SHAP] 缺 all_probs.pkl'); return
    # 重建与 31 号相同的训练数据（固定规则→划分→训练侧清洗→特征工程→LASSO 子集）
    df, _ = load_puc()
    idx = np.arange(len(df))
    tr_idx, te_idx = train_test_split(idx, test_size=0.3, random_state=SEED,
                                      stratify=df['Diabetes'])
    tr, te = df.iloc[tr_idx], df.iloc[te_idx]
    prep = fit_preprocessor(tr)
    tr_c, _, _ = apply_preprocessor(tr, prep, 'train')
    te_c, _, _ = apply_preprocessor(te, prep, 'test')
    Xtr = add_features_puc(tr_c.drop('Diabetes', axis=1))
    ytr = tr_c['Diabetes'].astype(int)
    Xte = add_features_puc(te_c.drop('Diabetes', axis=1))
    lasso = pd.read_csv(os.path.join(OUT_DIR, 'lasso_coefficients.csv'))
    keep = lasso[lasso['coef'].abs() > 0.001]['feature'].tolist()
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(Xtr[keep])
    Xte_s = sc.transform(Xte[keep])
    from 补充实验工具 import train_base_models, build_voting, build_stacking
    print('重建模型（供 SHAP）...')
    models = train_base_models(Xtr[keep], Xtr_s, ytr, 'puc')
    sel = pd.read_csv(os.path.join(OUT_DIR, 'oof_selection_PUC.csv'))
    line = sel[sel['step'] == 0]['detail'].iloc[0]
    sel_model = line.split('selected_model=')[1].split(';')[0]
    if sel_model == 'Stacking':
        m = build_stacking(models, Xtr_s, ytr)
    else:
        m = build_voting(models, Xtr_s, ytr)
    print('KernelSHAP（模型 %s，约 20~30 分钟）...' % sel_model)
    bg = shap.sample(Xtr_s, 50, random_state=SEED)
    sv = shap.KernelExplainer(m.predict_proba, bg).shap_values(Xte_s[:200])
    sv = sv[1] if isinstance(sv, list) else sv
    shap_df = pd.DataFrame({'feature': keep,
                            'mean_abs_shap': np.abs(sv).mean(axis=0)}) \
        .sort_values('mean_abs_shap', ascending=False)
    shap_df.to_csv(os.path.join(OUT_DIR, 'shap_voting.csv'), index=False)
    dfv = shap_df.head(10)
    vals = dfv['mean_abs_shap'].astype(float).values
    labels = dfv['feature'].tolist()
    fig, ax = plt.subplots(figsize=(10, 7))
    y_pos = np.arange(len(vals))
    colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.9, len(vals)))
    ax.barh(y_pos, vals, color=colors, edgecolor='black', linewidth=0.8)
    ax.set_yticks(y_pos); ax.set_yticklabels(labels)
    ax.set_xlabel('Mean |SHAP value|')
    ax.set_title('SHAP feature importance - PUC cohort (%s, leak-free rerun)' % sel_model)
    ax.invert_yaxis(); ax.grid(True, alpha=0.2, axis='x')
    plt.tight_layout()
    p = os.path.join(FIG_DIR, 'Figure5_SHAP_PUC.png')
    plt.savefig(p, dpi=300, bbox_inches='tight'); plt.close()
    print('已保存: %s' % p)
    print('SHAP 前3特征: %s' % ' > '.join(labels[:3]))


if __name__ == '__main__':
    os.makedirs(FIG_DIR, exist_ok=True)
    t0 = time.time()
    abl_figure()
    shap_figure()
    print('耗时 %.1f 分钟' % ((time.time() - t0) / 60))
