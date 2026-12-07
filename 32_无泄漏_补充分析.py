# -*- coding: utf-8 -*-
"""
32_无泄漏_补充分析.py — 无泄漏口径重跑补充分析（2026-12-05）
包含：
  A. 去葡萄糖敏感性（R2，剔除血糖派生特征；PUC Voting/XGB 两行 + Pima XGB 一行）
  B. 消融实验（4 版本，固定超参 Voting，阈值=主分析 Voting OOF 阈值；0.35 仅作 exploratory 对照）
  C. 双向跨队列迁移（A/A0/A-full/B/B0；主阈值=来源队列 OOF 阈值，0.35 标 exploratory fixed-threshold）
  D. 重复值敏感性（数据可信度：去可疑高频重复取值；对照组=主分析管线原样）
  E. 五次随机切分稳定性（Voting 主模型，种子 0~4；AUC 均值±SD/范围；阈值=主分析 OOF 阈值）
所有预处理均走 无泄漏预处理.py：固定规则→划分→训练侧 IQR/中位数。
Pima 独立流程不重跑（A 中 Pima 行、E 不涉及 Pima）。
输出 results_leakfix_1205/：R2_desugared.csv、ablation_results.csv、
  transportability_results.csv、credibility_sensitivity.csv、voting_5split_stability.csv
运行前需 30 号 + 31 号（读 OOF 阈值）。
"""
import io, os, sys, time
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LassoCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (roc_auc_score, recall_score, precision_score,
                             confusion_matrix, brier_score_loss)

from 工具函数 import bootstrap_auc_ci
from 补充实验工具 import qc_pima, lasso_select, train_base_models, build_voting
from 无泄漏预处理 import (load_puc, fit_preprocessor, apply_preprocessor,
                     add_features_puc, split_fixed)

OUT_DIR = 'results_leakfix_1205'
LOG_DIR = 'logs'
SEED = 42
THR_GRID = np.arange(0.10, 0.71, 0.05)
USE_SCALED = {'LR', 'SVM', 'Voting', 'Stacking'}
EXPLORE_THR = 0.35   # exploratory fixed-threshold sensitivity only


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
    path = os.path.join(LOG_DIR, '32_无泄漏补充分析_run.txt')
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


def puc_split_clean(df_fixed, split_seed=SEED):
    """固定规则后数据 → 划分 → 训练侧 IQR/中位数。返回 (train_c, test_c, prep)。"""
    tr, te = split_fixed(df_fixed, seed=split_seed)
    prep = fit_preprocessor(tr)
    tr_c, _, _ = apply_preprocessor(tr, prep, 'train')
    te_c, _, _ = apply_preprocessor(te, prep, 'test')
    return tr_c, te_c, prep


def build_puc_xy(df_c, drop_cols=None):
    X = add_features_puc(df_c.drop('Diabetes', axis=1))
    if drop_cols:
        X = X.drop(columns=[c for c in drop_cols if c in X.columns])
    return X, df_c['Diabetes'].astype(int)


def train_voting(Xtr, ytr):
    """与主分析一致：LASSO → 5 模型网格 → 软投票（5 成员）"""
    keep, coef = lasso_select(Xtr, ytr)
    Xtr_raw = Xtr[keep]
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(Xtr_raw)
    models = train_base_models(Xtr_raw, Xtr_s, ytr, 'puc')
    voting = build_voting(models, Xtr_s, ytr)
    return voting, keep, sc, models


def voting_predict(voting, sc, keep, Xte):
    return voting.predict_proba(sc.transform(Xte[keep]))[:, 1]


def load_oof_thr():
    """读取 30 号输出：主模型 OOF 阈值 + 七模型 OOF 阈值表"""
    oof = pd.read_csv(os.path.join(OUT_DIR, 'oof_metrics_PUC.csv'))
    sel = pd.read_csv(os.path.join(OUT_DIR, 'oof_selection_PUC.csv'))
    line = sel[sel['step'] == 0]['detail'].iloc[0]
    model = line.split('selected_model=')[1].split(';')[0]
    thr = float(line.split('oof_threshold=')[1].split(';')[0])
    return oof, model, thr


# ============================================================
def main():
    log_path = setup_log()
    os.makedirs(OUT_DIR, exist_ok=True)
    print('时间: %s' % time.strftime('%Y-%m-%d %H:%M:%S'))
    print('脚本: 32_无泄漏_补充分析.py')
    oof_df, sel_model, sel_thr = load_oof_thr()
    print('OOF 选中 %s，OOF 阈值 %.2f（exploratory 固定阈值 %.2f 仅作敏感性对照）'
          % (sel_model, sel_thr, EXPLORE_THR))
    XGB_OOF_THR = float(oof_df[oof_df['model'] == 'XGBoost']['OOF_best_thr'].iloc[0])
    print('XGB OOF 阈值 %.2f' % XGB_OOF_THR)

    df_fixed, flog = load_puc()

    # ================= A. 去葡萄糖（R2） =================
    print('\n===== A. 去葡萄糖敏感性（R2）=====')
    DROP_PUC = ['FPG', 'FFPG', 'Glucose_BMI', 'Metabolic_Risk']
    rows = []
    tr_c, te_c, _ = puc_split_clean(df_fixed)
    Xtr, ytr = build_puc_xy(tr_c, DROP_PUC)
    Xte, yte = build_puc_xy(te_c, DROP_PUC)
    voting, keep, sc, _ = train_voting(Xtr, ytr)
    prob_v = voting.predict_proba(sc.transform(Xte[keep]))[:, 1]
    for mname, prob in [('Voting', prob_v)]:
        thr_s, _ = f2_best_threshold(yte.values, prob)
        met = metrics_at(yte.values, prob, thr_s)
        met_o = metrics_at(yte.values, prob, sel_thr)
        auc_pt, lo, hi = bootstrap_auc_ci(yte.values, prob, n_boot=2000, seed=42)
        rows.append({'实验': 'R2-去糖', '队列': 'PUC', '模型': mname,
                     '剔除特征': '+'.join(DROP_PUC),
                     '候选特征数(剔糖后)': Xtr.shape[1], '保留特征数': len(keep),
                     '最终特征清单': ', '.join(keep),
                     '阈值(F2最优,测试扫描)': round(float(thr_s), 2),
                     'AUC': round(auc_pt, 4), 'AUC95%CI': '%.3f-%.3f' % (lo, hi),
                     'Recall': round(met['Recall'], 4), 'Specificity': round(met['Specificity'], 4),
                     'PPV': round(met['PPV'], 4), 'F2': round(met['F2'], 4),
                     'TP': met['TP'], 'FP': met['FP'], 'FN': met['FN'], 'TN': met['TN'],
                     '补:阈值(主OOF %.2f)' % sel_thr: sel_thr,
                     '补:Recall@OOFthr': round(met_o['Recall'], 4),
                     '补:Specificity@OOFthr': round(met_o['Specificity'], 4),
                     '补:PPV@OOFthr': round(met_o['PPV'], 4),
                     '补:F2@OOFthr': round(met_o['F2'], 4),
                     '补:FN@OOFthr': met_o['FN']})
        print('  PUC %s: AUC=%.4f (%.3f-%.3f) F2thr=%.2f F2=%.4f FN=%d | @OOFthr F2=%.4f FN=%d'
              % (mname, auc_pt, lo, hi, thr_s, met['F2'], met['FN'], met['F2'], met_o['FN']))

    # PUC XGB 行（剔糖后训练 XGB）
    spw = (ytr == 0).sum() / (ytr == 1).sum()
    xgb_m = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                              random_state=SEED, eval_metric='logloss',
                              scale_pos_weight=spw, use_label_encoder=False)
    xgb_m.fit(Xtr[keep], ytr)
    prob_x = xgb_m.predict_proba(Xte[keep])[:, 1]
    thr_s, _ = f2_best_threshold(yte.values, prob_x)
    met = metrics_at(yte.values, prob_x, thr_s)
    met_o = metrics_at(yte.values, prob_x, XGB_OOF_THR)
    auc_pt, lo, hi = bootstrap_auc_ci(yte.values, prob_x, n_boot=2000, seed=42)
    rows.append({'实验': 'R2-去糖', '队列': 'PUC', '模型': 'XGB',
                 '剔除特征': '+'.join(DROP_PUC),
                 '候选特征数(剔糖后)': Xtr.shape[1], '保留特征数': len(keep),
                 '最终特征清单': ', '.join(keep),
                 '阈值(F2最优,测试扫描)': round(float(thr_s), 2),
                 'AUC': round(auc_pt, 4), 'AUC95%CI': '%.3f-%.3f' % (lo, hi),
                 'Recall': round(met['Recall'], 4), 'Specificity': round(met['Specificity'], 4),
                 'PPV': round(met['PPV'], 4), 'F2': round(met['F2'], 4),
                 'TP': met['TP'], 'FP': met['FP'], 'FN': met['FN'], 'TN': met['TN'],
                 '补:阈值(主OOF %.2f)' % sel_thr: XGB_OOF_THR,
                 '补:Recall@OOFthr': round(met_o['Recall'], 4),
                 '补:Specificity@OOFthr': round(met_o['Specificity'], 4),
                 '补:PPV@OOFthr': round(met_o['PPV'], 4),
                 '补:F2@OOFthr': round(met_o['F2'], 4),
                 '补:FN@OOFthr': met_o['FN']})
    print('  PUC XGB: AUC=%.4f (%.3f-%.3f) F2thr=%.2f F2=%.4f FN=%d'
          % (auc_pt, lo, hi, thr_s, met['F2'], met['FN']))

    # Pima 行：Pima 独立流程不重跑 —— 从旧 R2 CSV 原样复制并标注
    old_r2 = pd.read_csv('results_extra/R2_desugared_sensitivity.csv')
    pima_row = old_r2[(old_r2['队列'] == 'Pima')].iloc[0].to_dict()
    pima_row['实验'] = 'R2-去糖(Pima独立流程未重跑,沿用1120旧值)'
    rows.append(pima_row)
    print('  Pima XGB 行沿用旧值（Pima 独立流程未重跑）: AUC=%s' % pima_row['AUC'])
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, 'R2_desugared.csv'),
                              index=False, encoding='utf-8-sig')

    # ================= B. 消融 =================
    print('\n===== B. 消融实验（固定超参 Voting）=====')
    def lasso_keep(Xtr, ytr):
        sc = StandardScaler()
        lasso = LassoCV(cv=5, random_state=SEED, max_iter=5000)
        lasso.fit(sc.fit_transform(Xtr), ytr)
        coef = pd.DataFrame({'feature': Xtr.columns, 'coef': lasso.coef_})
        keep = coef[coef['coef'].abs() > 0.001]['feature'].tolist()
        return keep if keep else list(Xtr.columns)

    def fixed_voting_eval(Xtr, Xte, ytr, yte):
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(Xtr); Xte_s = scaler.transform(Xte)
        v = VotingClassifier(estimators=[
            ('lr', LogisticRegression(C=0.1, max_iter=1000, random_state=SEED)),
            ('rf', RandomForestClassifier(n_estimators=100, max_depth=7, random_state=SEED)),
            ('xgb', xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1,
                                      random_state=SEED, use_label_encoder=False,
                                      eval_metric='logloss')),
            ('lgb', lgb.LGBMClassifier(n_estimators=100, max_depth=7, learning_rate=0.1,
                                       random_state=SEED, verbose=-1)),
            ('svm', SVC(C=0.5, kernel='rbf', probability=True, random_state=SEED)),
        ], voting='soft')
        v.fit(Xtr_s, ytr)
        return v.predict_proba(Xte_s)[:, 1]

    configs = [('A: 完整方案(特征工程+LASSO)', True, True),
               ('B: 无特征工程(原始+LASSO)', False, True),
               ('C: 无LASSO(特征工程+全特征)', True, False),
               ('D: 基线(原始+全特征)', False, False)]
    abl_rows = []
    tr_c, te_c, _ = puc_split_clean(df_fixed)   # 4 个版本共用同一划分与同一预处理
    for name, with_fe, use_lasso in configs:
        Xtr_f, ytr_f = build_puc_xy(tr_c, None)
        Xte_f, yte_f = build_puc_xy(te_c, None)
        if not with_fe:
            base_cols = [c for c in df_fixed.columns if c != 'Diabetes']
            Xtr_f, Xte_f = Xtr_f[base_cols], Xte_f[base_cols]
        if use_lasso:
            keep = lasso_keep(Xtr_f, ytr_f)
            Xtr_f, Xte_f = Xtr_f[keep], Xte_f[keep]
        prob = fixed_voting_eval(Xtr_f, Xte_f, ytr_f, yte_f)
        yv = yte_f.values
        out = {'version': name, 'n_features': Xtr_f.shape[1]}
        for tag, thr in [('主阈值(OOF %.2f)' % sel_thr, sel_thr),
                         ('exploratory@0.35', EXPLORE_THR)]:
            met = metrics_at(yv, prob, thr)
            out.update({'AUC_%s' % tag: round(met['AUC'], 4),
                        'Recall_%s' % tag: round(met['Recall'], 4),
                        'Specificity_%s' % tag: round(met['Specificity'], 4),
                        'miss_rate_%s' % tag: round(met['FN'] / max(met['FN'] + met['TP'], 1) * 100, 1),
                        'F2_%s' % tag: round(met['F2'], 4),
                        'FN_%s' % tag: met['FN'], 'TP_%s' % tag: met['TP'],
                        'FP_%s' % tag: met['FP'], 'TN_%s' % tag: met['TN']})
        abl_rows.append(out)
        print('  %s: 特征 %d | AUC@OOFthr=%.3f R=%.3f miss=%.1f%% | AUC@0.35=%.3f'
              % (name, Xtr_f.shape[1], out['AUC_主阈值(OOF %.2f)' % sel_thr],
                 out['Recall_主阈值(OOF %.2f)' % sel_thr],
                 out['miss_rate_主阈值(OOF %.2f)' % sel_thr],
                 out['AUC_exploratory@0.35']))
    pd.DataFrame(abl_rows).to_csv(os.path.join(OUT_DIR, 'ablation_results.csv'),
                                  index=False, encoding='utf-8-sig')

    # ================= C. 双向迁移 =================
    print('\n===== C. 双向跨队列迁移 =====')
    FEATS = ['Age', 'Glucose_mmol', 'BMI', 'DBP']
    XGB_PIMA = dict(n_estimators=100, max_depth=3, learning_rate=0.05,
                    random_state=SEED, eval_metric='logloss')
    XGB_CN = dict(n_estimators=200, max_depth=5, learning_rate=0.1,
                  random_state=SEED, eval_metric='logloss')

    def load_pima4():
        df = pd.read_csv('pima_diabetes.csv')
        for c in ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']:
            df[c] = df[c].replace(0, np.nan)
        out = pd.DataFrame({'Age': df['Age'].astype(float),
                            'Glucose_mmol': df['Glucose'] / 18.02,
                            'BMI': df['BMI'].astype(float),
                            'DBP': df['BloodPressure'].astype(float),
                            'y': df['Outcome'].astype(int)})
        return out.dropna(subset=['y']).reset_index(drop=True)

    def fit_xgb(params, X, y):
        p = dict(params)
        p['scale_pos_weight'] = (y == 0).sum() / max((y == 1).sum(), 1)
        return xgb.XGBClassifier(**p).fit(X, y)

    # PUC 侧：固定规则 → 划分(种子42) → 训练侧中位数（4 共同特征）
    tr_c, te_c, prep = puc_split_clean(df_fixed)
    # 注意键名映射：迁移特征 Glucose_mmol 对应 PUC 的 FPG
    med_c = {'Age': prep['medians']['Age'], 'Glucose_mmol': prep['medians']['FPG'],
             'BMI': prep['medians']['BMI'], 'DBP': prep['medians']['DBP']}

    def cn_frame(df_c):
        out = pd.DataFrame({'Age': df_c['Age'].astype(float),
                            'Glucose_mmol': df_c['FPG'].astype(float),
                            'BMI': df_c['BMI'].astype(float),
                            'DBP': df_c['DBP'].astype(float),
                            'y': df_c['Diabetes'].astype(int)})
        return out.reset_index(drop=True)

    cn_tr, cn_te = cn_frame(tr_c), cn_frame(te_c)
    cn_full = cn_frame(pd.concat([tr_c, te_c]).reset_index(drop=True))
    pima = load_pima4()
    pima_tr, pima_te = train_test_split(pima, test_size=0.3, stratify=pima['y'],
                                        random_state=SEED)
    med_p = pima_tr[['Age', 'Glucose_mmol', 'BMI', 'DBP']].median()
    print('PUC 训练 %d / 测试 %d；Pima 训练 %d / 测试 %d'
          % (len(cn_tr), len(cn_te), len(pima_tr), len(pima_te)))

    def imp(df, med):
        d = df.copy()
        for c in FEATS:
            d[c] = d[c].fillna(med[c])
        return d

    model_p = fit_xgb(XGB_PIMA, imp(pima_tr, med_p)[FEATS], pima_tr['y'])
    model_c = fit_xgb(XGB_CN, imp(cn_tr, med_c)[FEATS], cn_tr['y'])

    def evaluate(tag, y_true, prob, main_thr, src):
        out = {'experiment': tag, 'n_eval': len(y_true),
               'n_pos': int(np.sum(y_true)),
               'threshold_source': src,
               'threshold_main': main_thr}
        auc = roc_auc_score(y_true, prob)
        lo, hi = bootstrap_ci(y_true, prob)
        out['AUC'] = round(auc, 4)
        out['AUC_CI'] = '%.3f-%.3f' % (lo, hi)
        out['Brier'] = round(float(brier_score_loss(y_true, prob)), 4)
        for tcol, t in [('main', main_thr), ('exploratory_0.35', EXPLORE_THR)]:
            pred = (prob >= t).astype(int)
            out['Recall@%s' % tcol] = round(float(recall_score(y_true, pred)), 4)
        return out

    def bootstrap_ci(y_true, y_prob, n_boot=2000):
        rng = np.random.default_rng(SEED)
        y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
        stats = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(y_true), len(y_true))
            if len(np.unique(y_true[idx])) < 2:
                continue
            stats.append(roc_auc_score(y_true[idx], y_prob[idx]))
        return tuple(np.percentile(stats, [2.5, 97.5]))

    THR_PIMA_OOF = 0.20   # Pima Stacking OOF 阈值（Pima 独立流程未重跑，沿用）
    res = []
    prob_a = model_p.predict_proba(imp(cn_te, med_p)[FEATS])[:, 1]
    res.append(evaluate('A: Pima训练->PUC测试集', cn_te['y'].values, prob_a,
                        THR_PIMA_OOF, '来源队列(Pima) OOF 阈值'))
    prob_a0 = model_c.predict_proba(imp(cn_te, med_c)[FEATS])[:, 1]
    res.append(evaluate('A0(对照): PUC训练->PUC测试集', cn_te['y'].values, prob_a0,
                        sel_thr, '来源队列(PUC) OOF 阈值'))
    prob_af = model_p.predict_proba(imp(cn_full, med_p)[FEATS])[:, 1]
    res.append(evaluate('A-full(补充): Pima训练->PUC全量', cn_full['y'].values, prob_af,
                        THR_PIMA_OOF, '来源队列(Pima) OOF 阈值'))
    prob_b = model_c.predict_proba(imp(pima_te, med_c)[FEATS])[:, 1]
    res.append(evaluate('B: PUC训练->Pima测试集', pima_te['y'].values, prob_b,
                        sel_thr, '来源队列(PUC) OOF 阈值'))
    prob_b0 = model_p.predict_proba(imp(pima_te, med_p)[FEATS])[:, 1]
    res.append(evaluate('B0(对照): Pima训练->Pima测试集', pima_te['y'].values, prob_b0,
                        THR_PIMA_OOF, '来源队列(Pima) OOF 阈值'))
    tdf = pd.DataFrame(res)
    tdf.to_csv(os.path.join(OUT_DIR, 'transportability_results.csv'),
               index=False, encoding='utf-8-sig')
    print(tdf[['experiment', 'n_eval', 'AUC', 'AUC_CI', 'Brier',
               'Recall@main', 'Recall@exploratory_0.35']].to_string(index=False))
    loss_a = float(tdf[tdf['experiment'].str.startswith('A0')]['AUC'].iloc[0]) - \
             float(tdf[tdf['experiment'].str.startswith('A:')]['AUC'].iloc[0])
    print('A 相对 A0 的 AUC 损失 = %.3f' % loss_a)

    # ================= D. 重复值敏感性（数据可信度） =================
    print('\n===== D. 重复值敏感性（可疑高频重复取值） =====')
    SUSPICIOUS_MIN = 20
    df0 = df_fixed.copy()
    n_dup = int(df0.duplicated().sum())
    df0 = df0.drop_duplicates().reset_index(drop=True)
    rows_f = []
    for label, c in [('FPG', 'FPG'), ('BMI', 'BMI')]:
        for val, cnt in df0[c].value_counts().head(10).items():
            rows_f.append({'indicator': label, 'value': val, 'count': int(cnt),
                           'percent': '%.2f%%' % (100 * cnt / len(df0))})
    pd.DataFrame(rows_f).to_csv(os.path.join(OUT_DIR, 'frequent_values.csv'),
                                index=False, encoding='utf-8-sig')
    mask = df0['FPG'].isin(df0['FPG'].value_counts()[lambda s: s > SUSPICIOUS_MIN].index) | \
           df0['BMI'].isin(df0['BMI'].value_counts()[lambda s: s > SUSPICIOUS_MIN].index)
    print('可疑样本 %d 条 (%.1f%%)，剩余 %d 条' % (mask.sum(), 100 * mask.mean(), (~mask).sum()))

    def cred_run(dfc, tag):
        tr_c, te_c, _ = puc_split_clean(dfc)
        Xtr, ytr = build_puc_xy(tr_c, None)
        Xte, yte = build_puc_xy(te_c, None)
        voting, keep, sc, _ = train_voting(Xtr, ytr)
        prob = voting.predict_proba(sc.transform(Xte[keep]))[:, 1]
        yv = yte.values
        out = {'experiment': tag, 'n_train': len(tr_c), 'n_test': len(te_c),
               'n_test_pos': int(yte.sum())}
        for tcol, t in [('main(主OOF %.2f)' % sel_thr, sel_thr),
                        ('exploratory_0.35', EXPLORE_THR)]:
            met = metrics_at(yv, prob, t)
            out.update({'AUC': round(met['AUC'], 4),
                        'Recall_%s' % tcol: round(met['Recall'], 4),
                        'Specificity_%s' % tcol: round(met['Specificity'], 4),
                        'PPV_%s' % tcol: round(met['PPV'], 4),
                        'F2_%s' % tcol: round(met['F2'], 4),
                        'FN_%s' % tcol: met['FN']})
        auc_pt, lo, hi = bootstrap_auc_ci(yv, prob, n_boot=2000, seed=42)
        out['AUC_CI'] = '%.3f-%.3f' % (lo, hi)
        print('  [%s] n_test=%d AUC=%.4f R@main=%.3f FN@main=%d'
              % (tag, len(te_c), met['AUC'], out['Recall_main(主OOF %.2f)' % sel_thr],
                 out['FN_main(主OOF %.2f)' % sel_thr]))
        return out

    c1 = cred_run(df0, 'original (fixed rules + dedup, main pipeline)')
    c2 = cred_run(df0[~mask].reset_index(drop=True), 'suspicious repeated values removed')
    comp = pd.DataFrame([c1, c2])
    comp.to_csv(os.path.join(OUT_DIR, 'credibility_sensitivity.csv'),
                index=False, encoding='utf-8-sig')
    dauc = c1['AUC'] - c2['AUC']
    drec = (c1['Recall_main(主OOF %.2f)' % sel_thr] - c2['Recall_main(主OOF %.2f)' % sel_thr]) * 100
    print('AUC 下降 %.3f；召回率下降 %.1f pp（阈值 %.2f）' % (dauc, drec, sel_thr))

    # ================= E. 五次随机切分稳定性 =================
    print('\n===== E. Voting 五次随机切分稳定性（种子 0~4） =====')
    stab_rows = []
    for s in [0, 1, 2, 3, 4]:
        tr_c, te_c, _ = puc_split_clean(df_fixed, split_seed=s)
        Xtr, ytr = build_puc_xy(tr_c, None)
        Xte, yte = build_puc_xy(te_c, None)
        voting, keep, sc, _ = train_voting(Xtr, ytr)
        prob = voting.predict_proba(sc.transform(Xte[keep]))[:, 1]
        yv = yte.values
        met_m = metrics_at(yv, prob, sel_thr)
        met_35 = metrics_at(yv, prob, EXPLORE_THR)
        stab_rows.append({'seed': s, 'n_train': len(tr_c), 'n_test': len(te_c),
                          'n_test_pos': int(yte.sum()),
                          'LASSO_保留特征数': len(keep),
                          'threshold_main': sel_thr,
                          'test_AUC': round(met_m['AUC'], 4),
                          'Recall@main': round(met_m['Recall'], 4),
                          'Specificity@main': round(met_m['Specificity'], 4),
                          'PPV@main': round(met_m['PPV'], 4),
                          'F2@main': round(met_m['F2'], 4),
                          'missed@main': met_m['FN'],
                          'exploratory_thr': EXPLORE_THR,
                          'Recall@0.35': round(met_35['Recall'], 4),
                          'F2@0.35': round(met_35['F2'], 4),
                          'missed@0.35': met_35['FN']})
        print('  seed=%d test AUC=%.4f R@main=%.3f FN=%d'
              % (s, met_m['AUC'], met_m['Recall'], met_m['FN']))
    sdf = pd.DataFrame(stab_rows)
    aucs = sdf['test_AUC'].values
    recs = sdf['Recall@main'].values
    summary = {'seed': ['mean±SD', 'min~max'], 'n_train': ['', ''], 'n_test': ['', ''],
               'n_test_pos': ['', ''], 'LASSO_保留特征数': ['', ''],
               'threshold_main': ['', ''],
               'test_AUC': ['%.4f ± %.4f' % (aucs.mean(), aucs.std(ddof=1)),
                            '%.4f ~ %.4f' % (aucs.min(), aucs.max())],
               'Recall@main': ['%.4f ± %.4f' % (recs.mean(), recs.std(ddof=1)),
                               '%.4f ~ %.4f' % (recs.min(), recs.max())],
               'Specificity@main': ['', ''], 'PPV@main': ['', ''],
               'F2@main': ['', ''], 'missed@main': ['', ''],
               'exploratory_thr': ['', ''], 'Recall@0.35': ['', ''],
               'F2@0.35': ['', ''], 'missed@0.35': ['', '']}
    sdf = pd.concat([sdf, pd.DataFrame(summary)], ignore_index=True)
    sdf.to_csv(os.path.join(OUT_DIR, 'voting_5split_stability.csv'),
               index=False, encoding='utf-8-sig')
    print('五次切分 test AUC: %.4f ± %.4f (%.4f~%.4f)'
          % (aucs.mean(), aucs.std(ddof=1), aucs.min(), aucs.max()))

    print('\n完成。输出目录 %s | 日志 %s' % (OUT_DIR, log_path))


if __name__ == '__main__':
    main()
