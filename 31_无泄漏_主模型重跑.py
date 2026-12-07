# -*- coding: utf-8 -*-
"""
31_无泄漏_主模型重跑.py — PUC 无泄漏主分析管线重跑（2026-12-05）
流程（全部无泄漏）：
  固定规则 → 7:3 分层划分(种子42) → 训练侧估计 IQR/中位数并应用到两侧
  → 特征工程 → LASSO(仅训练集) → 5 模型网格搜索 → Voting/Stacking
  → 测试集一次性报告性评估（OOF 阈值口径为主，测试扫描为描述性补充）
  → Brier、风险四级分级、ROC/校准/DCA 图、DCA 净获益曲线数值。
输出（results_leakfix_1205/ + figures_leakfix_1205/）：
  table2_puc_full.csv            七模型 OOF+测试全数值（OOF 阈值口径 + 测试扫描口径）
  metrics_at_oof_thr_PUC.csv     测试集在各模型 OOF 阈值处的指标（协议口径）
  test_preprocess_exclusions.csv 测试/训练侧 IQR 排除明细（含误删检查）
  dca_net_benefit.csv            DCA 净获益曲线数值
  risk_stratification.csv        风险四级分级
  brier_summary.csv / y_test.npy / best_prob.npy / all_probs.pkl
  logs/31_无泄漏主模型_run.txt
需先运行 30_无泄漏_OOF选模.py（读取 OOF 阈值与选模结果）。
"""
import io, os, sys, time, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LassoCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (roc_auc_score, recall_score, precision_score,
                             confusion_matrix, roc_curve, brier_score_loss)

from 工具函数 import bootstrap_auc_ci, brier_with_bootstrap_ci, plot_calibration_curve
from 无泄漏预处理 import (load_puc, fit_preprocessor, apply_preprocessor,
                     add_features_puc)

OUT_DIR = 'results_leakfix_1205'
FIG_DIR = 'figures_leakfix_1205'
LOG_DIR = 'logs'
OOF_DIR = 'results_leakfix_1205'
SEED = 42
N_BOOT = 2000
THR_GRID = np.arange(0.10, 0.71, 0.05)
USE_SCALED = {'LR', 'SVM', 'Voting', 'Stacking'}
MODEL_ORDER = ['LR', 'SVM', 'RF', 'XGB', 'LGB', 'Voting', 'Stacking']
NAME_MAP = {'LR': 'LR', 'SVM': 'SVM', 'RF': 'RF', 'XGB': 'XGBoost',
            'LGB': 'LightGBM', 'Voting': 'Voting', 'Stacking': 'Stacking'}

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False


class Tee(object):
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            s.write(data); s.flush()
    def flush(self):
        for s in self.streams:
            s.flush()


def setup_log():
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, '31_无泄漏主模型_run.txt')
    f = io.open(path, 'w', encoding='utf-8')
    sys.stdout = Tee(sys.__stdout__, f)
    return path


def f2_best_threshold(y, prob):
    best_f2, best_thr = 0, 0.5
    for thr in THR_GRID:
        yp = (prob > thr).astype(int)
        r, p = recall_score(y, yp), precision_score(y, yp)
        if p + r > 0:
            f2 = 5 * p * r / (4 * p + r)
            if f2 > best_f2:
                best_f2, best_thr = f2, thr
    return best_thr, best_f2


def metrics_at(y, prob, thr):
    yp = (prob > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp).ravel()
    rec = recall_score(y, yp)
    prec = precision_score(y, yp)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    f2 = 5 * prec * rec / (4 * prec + rec) if (prec + rec) > 0 else 0
    return {'Threshold': float(thr), 'AUC': roc_auc_score(y, prob),
            'Recall': rec, 'Specificity': spec, 'PPV': prec, 'F2': f2,
            'TP': int(tp), 'FP': int(fp), 'FN': int(fn), 'TN': int(tn)}


def train_all(Xtr_raw, Xtr_s, ytr):
    models = {}
    lr_grid = GridSearchCV(
        LogisticRegression(max_iter=3000, random_state=SEED, class_weight='balanced'),
        {'C': [0.01, 0.05, 0.1, 0.5, 1, 2]}, cv=5, scoring='roc_auc', n_jobs=1)
    lr_grid.fit(Xtr_s, ytr)
    models['LR'] = lr_grid.best_estimator_

    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=SEED, class_weight='balanced', n_jobs=1),
        {'n_estimators': [100, 200], 'max_depth': [7, 10], 'min_samples_split': [2, 5]},
        cv=5, scoring='roc_auc', n_jobs=1)
    rf_grid.fit(Xtr_raw, ytr)
    models['RF'] = rf_grid.best_estimator_

    spw = (ytr == 0).sum() / (ytr == 1).sum()
    xgb_grid = GridSearchCV(
        xgb.XGBClassifier(eval_metric='logloss', random_state=SEED,
                          scale_pos_weight=spw, use_label_encoder=False),
        {'n_estimators': [100, 200], 'max_depth': [3, 5], 'learning_rate': [0.05, 0.1]},
        cv=5, scoring='roc_auc', n_jobs=1)
    xgb_grid.fit(Xtr_raw, ytr)
    models['XGB'] = xgb_grid.best_estimator_

    lgb_grid = GridSearchCV(
        lgb.LGBMClassifier(random_state=SEED, verbose=-1, class_weight='balanced'),
        {'n_estimators': [100, 200], 'max_depth': [5, 7], 'learning_rate': [0.05, 0.1]},
        cv=5, scoring='roc_auc', n_jobs=1)
    lgb_grid.fit(Xtr_raw, ytr)
    models['LGB'] = lgb_grid.best_estimator_

    svm_grid = GridSearchCV(
        SVC(probability=True, random_state=SEED, class_weight='balanced'),
        {'C': [0.5, 1, 2], 'gamma': ['scale', 'auto']}, cv=5, scoring='roc_auc', n_jobs=1)
    svm_grid.fit(Xtr_s, ytr)
    models['SVM'] = svm_grid.best_estimator_

    voting = VotingClassifier(estimators=[(k, v) for k, v in models.items()],
                              voting='soft', n_jobs=1)
    voting.fit(Xtr_s, ytr)
    models['Voting'] = voting

    stacking = StackingClassifier(
        estimators=[('LR', models['LR']), ('RF', models['RF']), ('XGB', models['XGB'])],
        final_estimator=LogisticRegression(class_weight='balanced'),
        cv=5, stack_method='predict_proba')
    stacking.fit(Xtr_s, ytr)
    models['Stacking'] = stacking
    return models


def main():
    log_path = setup_log()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    print('时间: %s' % time.strftime('%Y-%m-%d %H:%M:%S'))
    print('脚本: 31_无泄漏_主模型重跑.py（PUC 主分析，无泄漏预处理）')
    import sklearn
    print('Python %s | sklearn %s | numpy %s | pandas %s | xgb %s | lgb %s'
          % (sys.version.split()[0], sklearn.__version__, np.__version__,
             pd.__version__, xgb.__version__, lgb.__version__))
    print('SEED=%d | bootstrap n=%d | 阈值网格 %s' % (SEED, N_BOOT, np.array2string(THR_GRID, precision=2)))

    # 读取 30 号 OOF 结果
    oof_p = os.path.join(OOF_DIR, 'oof_metrics_PUC.csv')
    if not os.path.exists(oof_p):
        raise SystemExit('缺少 %s，请先运行 30_无泄漏_OOF选模.py' % oof_p)
    oof_df = pd.read_csv(oof_p)
    sel_df = pd.read_csv(os.path.join(OOF_DIR, 'oof_selection_PUC.csv'))
    line = sel_df[sel_df['step'] == 0]['detail'].iloc[0]
    sel_model = line.split('selected_model=')[1].split(';')[0]
    sel_thr = float(line.split('oof_threshold=')[1].split(';')[0])
    print('OOF 选中模型: %s，OOF 阈值 %.2f' % (sel_model, sel_thr))

    # ===== 预处理 =====
    df, flog = load_puc()
    idx = np.arange(len(df))
    tr_idx, te_idx = train_test_split(idx, test_size=0.3, random_state=SEED,
                                      stratify=df['Diabetes'])
    train_df, test_df = df.iloc[tr_idx], df.iloc[te_idx]
    prep = fit_preprocessor(train_df)
    train_c, d_tr, mis_tr = apply_preprocessor(train_df, prep, 'train')
    test_c, d_te, mis_te = apply_preprocessor(test_df, prep, 'test')
    print('训练 %d(阳性%d)→IQR后 %d(阳性%d) | 测试 %d(阳性%d)→IQR后 %d(阳性%d)'
          % (d_tr['n_in'], d_tr['pos_in'], d_tr['n_out'], d_tr['pos_out'],
             d_te['n_in'], d_te['pos_in'], d_te['n_out'], d_te['pos_out']))
    print('训练侧 IQR 删除 %d(阳性%d) %s' % (d_tr['n_iqr_dropped'], d_tr['pos_iqr_dropped'], d_tr['iqr_per_col']))
    print('测试侧 IQR 删除 %d(阳性%d) %s' % (d_te['n_iqr_dropped'], d_te['pos_iqr_dropped'], d_te['iqr_per_col']))

    ex_rows = []
    for r in flog:
        ex_rows.append({'stage': r['step'], 'part': 'fixed', 'n_excluded': r['n_excluded'],
                        'pos_excluded': r['pos_excluded'], 'n_after': r['n_after'],
                        'pos_after': r['pos_after'], 'note': r.get('note', '')})
    for d in (d_tr, d_te):
        ex_rows.append({'stage': 'IQR×1.5(训练侧界限，%s)' % d['split'], 'part': 'iqr',
                        'n_excluded': d['n_iqr_dropped'], 'pos_excluded': d['pos_iqr_dropped'],
                        'n_after': d['n_out'], 'pos_after': d['pos_out'],
                        'note': d['iqr_per_col']})
    for m in mis_tr + mis_te:
        ex_rows.append({'stage': 'IQR误删检查 %s' % m['trigger_col'], 'part': 'misdel',
                        'n_excluded': m['n_dropped'], 'pos_excluded': m['pos_dropped'],
                        'n_after': '', 'pos_after': '',
                        'note': 'FPG≥7:%d(阳性%d) | BMI≥28:%d(阳性%d) | 高糖或高BMI:%d'
                                % (m['n_FPG_ge_7'], m['n_FPG_ge_7_and_pos'],
                                   m['n_BMI_ge_28'], m['n_BMI_ge_28_and_pos'],
                                   m['n_high_glucose_or_bmi'])})
    pd.DataFrame(ex_rows).to_csv(os.path.join(OUT_DIR, 'test_preprocess_exclusions.csv'),
                                 index=False, encoding='utf-8-sig')

    # ===== 特征工程 + LASSO + 模型 =====
    Xtr = add_features_puc(train_c.drop('Diabetes', axis=1))
    ytr = train_c['Diabetes'].astype(int)
    Xte = add_features_puc(test_c.drop('Diabetes', axis=1))
    yte = test_c['Diabetes'].astype(int)

    sc0 = StandardScaler()
    lasso = LassoCV(cv=5, random_state=SEED, max_iter=5000)
    lasso.fit(sc0.fit_transform(Xtr), ytr)
    coef_df = pd.DataFrame({'feature': Xtr.columns, 'coef': lasso.coef_})
    keep = coef_df[coef_df['coef'].abs() > 0.001]['feature'].tolist() or Xtr.columns.tolist()
    coef_df.sort_values('coef', key=abs, ascending=False).to_csv(
        os.path.join(OUT_DIR, 'lasso_coefficients.csv'), index=False, encoding='utf-8-sig')
    print('LASSO 保留 %d/%d 特征: %s' % (len(keep), Xtr.shape[1], ', '.join(keep)))

    Xtr_raw, Xte_raw = Xtr[keep], Xte[keep]
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr_raw)
    Xte_s = scaler.transform(Xte_raw)

    print('训练 7 个模型...')
    models = train_all(Xtr_raw, Xtr_s, ytr)

    # ===== 评估：OOF 阈值口径（协议） + 测试扫描（描述性） =====
    yte_v = yte.values
    rows, oof_thr_rows, prob_dict = [], [], {}
    for m in MODEL_ORDER:
        Xv = Xte_s if m in USE_SCALED else Xte_raw
        prob = models[m].predict_proba(Xv)[:, 1]
        prob_dict[m] = prob
        oof_row = oof_df[oof_df['model'] == NAME_MAP[m]].iloc[0]
        thr_oof = float(oof_row['OOF_best_thr'])
        met_oof = metrics_at(yte_v, prob, thr_oof)
        auc_pt, lo, hi = bootstrap_auc_ci(yte_v, prob, n_boot=N_BOOT, seed=SEED)
        brier = brier_score_loss(yte_v, prob)
        thr_scan, _ = f2_best_threshold(yte_v, prob)
        met_scan = metrics_at(yte_v, prob, thr_scan)
        rows.append({'Model': NAME_MAP[m],
                     'OOF_AUC': oof_row['OOF_AUC'],
                     'OOF_AUC_CI_low': oof_row['OOF_AUC_CI_low'],
                     'OOF_AUC_CI_high': oof_row['OOF_AUC_CI_high'],
                     'OOF_F2': oof_row['OOF_F2'], 'OOF_threshold': thr_oof,
                     'OOF_Recall': oof_row['OOF_Recall'],
                     'OOF_Specificity': oof_row['OOF_Specificity'],
                     'OOF_PPV': oof_row['OOF_PPV'], 'OOF_FN': int(oof_row['FN']),
                     'Test_AUC': auc_pt, 'Test_AUC_CI_low': lo, 'Test_AUC_CI_high': hi,
                     'Test_at_OOF_thr': thr_oof,
                     'Test_Recall': met_oof['Recall'], 'Test_Specificity': met_oof['Specificity'],
                     'Test_PPV': met_oof['PPV'], 'Test_F2': met_oof['F2'],
                     'Test_FN': met_oof['FN'], 'Test_TP': met_oof['TP'],
                     'Test_FP': met_oof['FP'], 'Test_TN': met_oof['TN'],
                     'Brier': brier,
                     'Test_scan_thr': met_scan['Threshold'], 'Test_scan_F2': met_scan['F2'],
                     'Test_scan_Recall': met_scan['Recall'],
                     'Test_scan_Specificity': met_scan['Specificity'],
                     'Test_scan_PPV': met_scan['PPV'], 'Test_scan_FN': met_scan['FN']})
        oof_thr_rows.append({'Model': NAME_MAP[m], 'OOF_threshold': thr_oof,
                             'AUC': met_oof['AUC'], 'Recall': met_oof['Recall'],
                             'Specificity': met_oof['Specificity'], 'PPV': met_oof['PPV'],
                             'F2': met_oof['F2'], 'Missed': met_oof['FN'],
                             'TP': met_oof['TP'], 'FP': met_oof['FP'],
                             'FN': met_oof['FN'], 'TN': met_oof['TN']})
        print('  %-9s AUC=%.4f (%.4f-%.4f) Brier=%.4f | OOFthr=%.2f R=%.3f Spec=%.3f P=%.3f F2=%.3f FN=%d'
              % (NAME_MAP[m], auc_pt, lo, hi, brier, thr_oof, met_oof['Recall'],
                 met_oof['Specificity'], met_oof['PPV'], met_oof['F2'], met_oof['FN']))

    t2 = pd.DataFrame(rows)
    t2['OOF_selected'] = t2['Model'] == NAME_MAP.get(sel_model, sel_model)
    t2 = t2.sort_values('OOF_F2', ascending=False)
    t2.round(4).to_csv(os.path.join(OUT_DIR, 'table2_puc_full.csv'),
                       index=False, encoding='utf-8-sig')
    pd.DataFrame(oof_thr_rows).round(4).to_csv(
        os.path.join(OUT_DIR, 'metrics_at_oof_thr_PUC.csv'),
        index=False, encoding='utf-8-sig')

    # ===== 选中模型：主结果 =====
    best_name = sel_model
    best_prob = prob_dict[best_name]
    met_main = metrics_at(yte_v, best_prob, sel_thr)
    auc_pt, lo, hi = bootstrap_auc_ci(yte_v, best_prob, n_boot=N_BOOT, seed=SEED)
    print('\n主模型 %s @ OOF 阈值 %.2f: AUC=%.4f (%.4f-%.4f) R=%.3f Spec=%.3f F2=%.3f FN=%d'
          % (best_name, sel_thr, auc_pt, lo, hi, met_main['Recall'],
             met_main['Specificity'], met_main['F2'], met_main['FN']))

    # ===== Brier =====
    br = brier_with_bootstrap_ci(yte_v, best_prob, n_boot=N_BOOT, seed=SEED)
    print('Brier(主模型) %.4f (%.4f-%.4f)' % (br['brier'], br['ci_low'], br['ci_high']))
    brier_rows = [{'Model': NAME_MAP[m], 'Brier': brier_score_loss(yte_v, prob_dict[m])}
                  for m in MODEL_ORDER]
    brier_rows.append({'Model': '%s(主模型,CI)' % NAME_MAP[best_name],
                       'Brier': '%.4f (%.4f-%.4f)' % (br['brier'], br['ci_low'], br['ci_high'])})
    pd.DataFrame(brier_rows).to_csv(os.path.join(OUT_DIR, 'brier_summary.csv'),
                                    index=False, encoding='utf-8-sig')
    plot_calibration_curve(yte_v, best_prob, 'PUC',
                           save_path=os.path.join(FIG_DIR, 'calibration_curve.png'))

    # ===== 风险四级分级 =====
    def risk_level(p):
        return '低风险' if p < 0.25 else '中风险' if p < 0.5 else '高风险' if p < 0.75 else '极高风险'
    y_pred = (best_prob > sel_thr).astype(int)
    risk_df = pd.DataFrame({'实际': yte_v, '概率': best_prob,
                            '风险等级': [risk_level(p) for p in best_prob],
                            '预测': y_pred})
    risk_df.to_csv(os.path.join(OUT_DIR, 'risk_stratification.csv'),
                   index=False, encoding='utf-8-sig')
    order = ['低风险', '中风险', '高风险', '极高风险']
    order_en = ['Low risk\n(<0.25)', 'Moderate\n(0.25-0.50)', 'High\n(0.50-0.75)', 'Very high\n(>=0.75)']
    counts = [int((risk_df['风险等级'] == lv).sum()) for lv in order]
    prev = [risk_df[risk_df['风险等级'] == lv]['实际'].mean() * 100 for lv in order]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(order_en, counts, color=['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c'])
    for b, c, p in zip(bars, counts, prev):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 8,
                'n=%d\nprevalence %.1f%%' % (c, p), ha='center', fontsize=10)
    ax.set_ylabel('Number of subjects')
    ax.set_title('Risk Stratification - PUC Cohort (leak-free rerun)')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'risk_stratification.png'), dpi=300)
    plt.close()
    print('风险分级: ' + ', '.join('%s %d人(%.1f%%)' % (lv, c, p) for lv, c, p in zip(order, counts, prev)))

    # ===== ROC =====
    fpr, tpr, _ = roc_curve(yte_v, best_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, 'b-', linewidth=2,
             label='%s (AUC=%.3f)' % (NAME_MAP[best_name], auc_pt))
    plt.plot([0, 1], [0, 1], 'r--', linewidth=1.5, label='Random')
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - PUC (leak-free rerun)')
    plt.legend(loc='lower right'); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'roc_curve.png'), dpi=300)
    plt.close()

    # ===== DCA + 净获益曲线数值 =====
    def net_benefit(y_true, prob, t):
        yp = (prob > t).astype(int)
        tp = np.sum((y_true == 1) & (yp == 1))
        fp = np.sum((y_true == 0) & (yp == 1))
        return float(tp / len(y_true) - fp / len(y_true) * (t / (1 - t)))
    ths = np.arange(0.01, 0.50, 0.02)
    nb_model = [net_benefit(yte_v, best_prob, t) for t in ths]
    nb_all = [float(max(0, yte_v.mean() - t / (1 - t) * (1 - yte_v.mean()))) for t in ths]
    nb_none = [0.0] * len(ths)
    pd.DataFrame({'threshold': ths, 'net_benefit_model': nb_model,
                  'net_benefit_treat_all': nb_all,
                  'net_benefit_treat_none': nb_none,
                  'prevalence': float(yte_v.mean()), 'n_test': len(yte_v)}
                 ).round(6).to_csv(os.path.join(OUT_DIR, 'dca_net_benefit.csv'),
                                   index=False, encoding='utf-8-sig')
    plt.figure(figsize=(8, 6))
    plt.plot(ths, nb_model, 'b-', linewidth=2, label='%s Ensemble' % NAME_MAP[best_name])
    plt.plot(ths, nb_all, 'g--', linewidth=1.5, label='Treat All')
    plt.plot(ths, nb_none, 'r--', linewidth=1.5, label='Treat None')
    plt.axvline(x=sel_thr, color='purple', linestyle=':', linewidth=2,
                label='OOF threshold = %.2f' % sel_thr)
    plt.xlabel('Risk Threshold'); plt.ylabel('Net Benefit')
    plt.title('Decision Curve Analysis - PUC (leak-free rerun)')
    plt.legend(loc='upper right'); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'decision_curve.png'), dpi=300)
    plt.close()
    i_max = int(np.argmax(nb_model))
    print('DCA 最大净获益 %.4f @ 阈值 %.2f' % (nb_model[i_max], ths[i_max]))

    # ===== 阈值敏感性曲线 =====
    ths2 = np.arange(0.10, 0.701, 0.05)
    rec, spe, mis = [], [], []
    for t in ths2:
        m = metrics_at(yte_v, best_prob, t)
        rec.append(m['Recall']); spe.append(m['Specificity'])
        mis.append(m['FN'] / max(m['FN'] + m['TP'], 1))
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(ths2, rec, 'b-o', linewidth=2.5, markersize=8, label='Recall (sensitivity)')
    ax.plot(ths2, spe, 'g-s', linewidth=2.5, markersize=8, label='Specificity')
    ax.plot(ths2, mis, 'r-^', linewidth=2.5, markersize=8, label='Miss rate')
    ax.axvline(x=sel_thr, color='purple', linestyle='--', linewidth=2.5,
               label='OOF threshold = %.2f' % sel_thr)
    ax.set_xlabel('Threshold'); ax.set_ylabel('Metric value')
    ax.set_title('Threshold-performance curve - PUC (leak-free rerun)')
    ax.legend(loc='center right'); ax.grid(True, alpha=0.3)
    ax.set_xlim([0.05, 0.75]); ax.set_ylim([0, 1.05])
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'threshold_curve.png'), dpi=300)
    plt.close()

    # ===== 存档 =====
    np.save(os.path.join(OUT_DIR, 'y_test.npy'), yte_v)
    np.save(os.path.join(OUT_DIR, 'best_prob.npy'), best_prob)
    pickle.dump(prob_dict, open(os.path.join(OUT_DIR, 'all_probs.pkl'), 'wb'))
    pd.DataFrame({'y_true': yte_v, 'prob': best_prob}).to_csv(
        os.path.join(OUT_DIR, 'test_predictions.csv'), index=False)

    print('\n' + '=' * 70)
    print('完成！主模型 %s：AUC=%.4f，R=%.3f，FN=%d。输出 %s | 图 %s | 日志 %s'
          % (best_name, auc_pt, met_main['Recall'], met_main['FN'], OUT_DIR, FIG_DIR, log_path))
    print('=' * 70)


if __name__ == '__main__':
    main()
