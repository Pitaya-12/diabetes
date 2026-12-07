# -*- coding: utf-8 -*-
"""
30_无泄漏_OOF选模.py — PUC 队列无泄漏 5 折 OOF 选模（2026-12-05）
修正 25 号脚本的预处理信息泄漏：
  · 固定规则（哨兵/生理范围/核心缺失≥3/完全重复行）在划分前执行；
  · 7:3 分层划分（种子 42）定位训练行，测试行随即丢弃（全程不读写测试集）；
  · 五折 OOF：每个训练折【重新估计】IQR 参数与列中位数，再应用到对应验证折
    （越界删行按折内训练界限判定，缺失用折内训练中位数填补），不能全训练集算一次供五折共用；
  · 折内 LASSO + 折内网格搜索 + 折内集成（与 25 号完全一致）。
输出（results_leakfix_1205/）：
  oof_metrics_PUC.csv / oof_selection_PUC.csv / oof_fold_features_PUC.csv
  oof_fold_exclusions.csv（每折排除数+阳性数）/ fixed_rules_log.csv
  logs/30_无泄漏OOF_run.txt
"""
import io, os, sys, time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from 补充实验工具 import (lasso_select, train_base_models, build_voting,
                      build_stacking, predict_all, f2_best_threshold,
                      metrics_at, SEED, THR_GRID)
from 工具函数 import bootstrap_auc_ci
from 无泄漏预处理 import (load_puc, fit_preprocessor, apply_preprocessor,
                     add_features_puc, prune_mask)

OUT_DIR = 'results_leakfix_1205'
LOG_DIR = 'logs'
MODEL_ORDER = ['LR', 'SVM', 'RF', 'XGB', 'LGB', 'Voting', 'Stacking']
NAME_MAP = {'LR': 'LR', 'SVM': 'SVM', 'RF': 'RF', 'XGB': 'XGBoost',
            'LGB': 'LightGBM', 'Voting': 'Voting', 'Stacking': 'Stacking'}
RECALL_GATE = 0.92   # §2.4.1 第 (1) 级，预设固定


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
    path = os.path.join(LOG_DIR, '30_无泄漏OOF_run.txt')
    f = io.open(path, 'w', encoding='utf-8')
    sys.stdout = Tee(sys.__stdout__, f)
    return path


def select_by_rule(df):
    """§2.4.1 全规则：recall>=0.92 → 最高 F2 → 最少漏诊 → 最高特异度。"""
    trace = []
    cand = df[df['OOF_Recall'] >= RECALL_GATE].copy()
    if len(cand):
        trace.append('第1级 recall>=%.2f：保留 %d 个模型 [%s]'
                     % (RECALL_GATE, len(cand), ', '.join(cand['model'])))
    else:
        trace.append('第1级 recall>=%.2f：无模型达标——退化为全池并显式警告' % RECALL_GATE)
        cand = df.copy()
    cand = cand.sort_values(['OOF_F2', 'FN', 'OOF_Specificity'],
                            ascending=[False, True, False]).reset_index(drop=True)
    top_f2 = cand.loc[0, 'OOF_F2']
    s2 = cand[cand['OOF_F2'] == top_f2]
    trace.append('第2级 最高F2：胜出 %s（OOF F2=%.4f）' % (s2.loc[0, 'model'], top_f2)
                 if len(s2) == 1 else
                 '第2级 最高F2：并列 %s（%.4f），进入第3级' % (', '.join(s2['model']), top_f2))
    s3 = s2[s2['FN'] == s2['FN'].min()]
    if len(s2) > 1:
        trace.append('第3级 最少漏诊：胜出 %s（FN=%d）' % (s3.loc[0, 'model'], int(s3.loc[0, 'FN']))
                     if len(s3) == 1 else
                     '第3级 最少漏诊：并列 %s（FN=%d），进入第4级' % (', '.join(s3['model']), int(s3.loc[0, 'FN'])))
    s4 = s3[s3['OOF_Specificity'] == s3['OOF_Specificity'].max()]
    if len(s3) > 1:
        trace.append('第4级 最高特异度：胜出 %s' % s4.loc[0, 'model'] if len(s4) == 1
                     else '第4级 最高特异度：仍并列，取排序首位 %s' % s4.loc[0, 'model'])
    sel = s4.sort_values(['OOF_F2', 'FN', 'OOF_Specificity'],
                         ascending=[False, True, False]).iloc[0]
    trace.append('最终选中：%s（OOF F2=%.4f, OOF Recall=%.4f, OOF 阈值=%.2f）'
                 % (sel['model'], sel['OOF_F2'], sel['OOF_Recall'], sel['OOF_best_thr']))
    return sel, trace


def main():
    log_path = setup_log()
    os.makedirs(OUT_DIR, exist_ok=True)
    print('时间: %s' % time.strftime('%Y-%m-%d %H:%M:%S'))
    print('脚本: 30_无泄漏_OOF选模.py（PUC，折内重估 IQR/中位数，不读写测试集）')
    import sklearn, xgboost, lightgbm
    print('Python %s | sklearn %s | numpy %s | pandas %s | xgb %s | lgb %s'
          % (sys.version.split()[0], sklearn.__version__, np.__version__,
             pd.__version__, xgboost.__version__, lightgbm.__version__))
    print('SEED=%d | 阈值网格 %s | 选模规则 recall>=%.2f→maxF2→minFN→maxSpec'
          % (SEED, np.array2string(THR_GRID, precision=2), RECALL_GATE))

    # ---- 固定规则 + 7:3 划分（测试行丢弃）----
    df, flog = load_puc()
    pd.DataFrame(flog).to_csv(os.path.join(OUT_DIR, 'fixed_rules_log.csv'),
                              index=False, encoding='utf-8-sig')
    print('\n固定规则日志:')
    for r in flog:
        print('  %s | 排除 %d (阳性 %d) | 剩 %d (阳性 %d) %s'
              % (r['step'], r['n_excluded'], r['pos_excluded'],
                 r['n_after'], r['pos_after'], r.get('note', '')))
    idx = np.arange(len(df))
    idx_tr, idx_te = train_test_split(idx, test_size=0.3, random_state=SEED,
                                      stratify=df['Diabetes'])
    train_df = df.iloc[idx_tr].reset_index(drop=True)
    print('[PUC] 训练集 %d 例（阳性 %d）| 测试集 %d 例已丢弃，不进入任何后续步骤'
          % (len(train_df), int(train_df['Diabetes'].sum()), len(idx_te)))

    ytr_all = train_df['Diabetes'].astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = {m: np.zeros(len(train_df)) for m in MODEL_ORDER}
    oof_valid = np.zeros(len(train_df), dtype=bool)   # 验证折存活标记
    fold_records, fold_excl = [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(train_df, ytr_all), 1):
        ftr = train_df.iloc[tr_idx]
        fva = train_df.iloc[va_idx]
        # 折内重新估计 IQR 参数与中位数（禁止全训练集算一次供五折共用）
        prep = fit_preprocessor(ftr)
        ftr_c, d1, _ = apply_preprocessor(ftr, prep, 'fold%d_train' % fold)
        fva_c, d2, mis = apply_preprocessor(fva, prep, 'fold%d_val' % fold)
        for tag, d in [('train', d1), ('val', d2)]:
            fold_excl.append({'fold': fold, 'part': tag,
                              'n_in': d['n_in'], 'pos_in': d['pos_in'],
                              'n_iqr_dropped': d['n_iqr_dropped'],
                              'pos_iqr_dropped': d['pos_iqr_dropped'],
                              'per_col': d['iqr_per_col']})
        for m in mis:
            m['fold'] = fold
            fold_excl.append({'fold': fold, 'part': 'misdel_detail',
                              'n_in': '', 'pos_in': '',
                              'n_iqr_dropped': m['n_dropped'],
                              'pos_iqr_dropped': m['pos_dropped'],
                              'per_col': '%s | FPG≥7:%d(阳性%d) BMI≥28:%d(阳性%d)'
                                         % (m['trigger_col'], m['n_FPG_ge_7'],
                                            m['n_FPG_ge_7_and_pos'],
                                            m['n_BMI_ge_28'], m['n_BMI_ge_28_and_pos'])})

        # 特征工程（清洗后）
        Xtr_f = add_features_puc(ftr_c.drop('Diabetes', axis=1))
        ytr_f = ftr_c['Diabetes'].astype(int)
        Xva_f = add_features_puc(fva_c.drop('Diabetes', axis=1))

        # 折内 LASSO（仅折内训练部分）
        keep, coef = lasso_select(Xtr_f, ytr_f)
        for feat in Xtr_f.columns:
            fold_records.append({'fold': fold, 'feature': feat, 'selected': feat in keep})
        Xtr_raw, Xva_raw = Xtr_f[keep], Xva_f[keep]
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr_raw)
        Xva_s = sc.transform(Xva_raw)

        models = train_base_models(Xtr_raw, Xtr_s, ytr_f, 'puc')
        voting = build_voting(models, Xtr_s, ytr_f)
        stacking = build_stacking(models, Xtr_s, ytr_f)
        probs = predict_all(models, voting, stacking, Xva_raw, Xva_s)

        # 验证折存活行写回 OOF（被折内 IQR 删除的行无 OOF 预测）
        keep_mask_va = prune_mask(fva, prep['bounds']).values
        surv = va_idx[keep_mask_va]
        assert len(surv) == len(fva_c), '验证折存活行数对齐失败'
        for m in MODEL_ORDER:
            oof[m][surv] = probs[m]
        oof_valid[surv] = True
        print('  [PUC] fold %d/5 完成（折内 LASSO 保留 %d/%d | 训练折删 %d、验证折删 %d）'
              % (fold, len(keep), Xtr_f.shape[1], d1['n_iqr_dropped'], d2['n_iqr_dropped']))

    n_oof = int(oof_valid.sum())
    print('\nOOF 覆盖 %d/%d 训练行（%d 行被所属验证折的折内 IQR 规则删除，无 OOF 预测）'
          % (n_oof, len(train_df), len(train_df) - n_oof))
    y_oof = ytr_all.values[oof_valid]

    rows = []
    for m in MODEL_ORDER:
        prob = oof[m][oof_valid]
        thr, _ = f2_best_threshold(y_oof, prob)
        met = metrics_at(y_oof, prob, thr)
        auc_pt, auc_lo, auc_hi = bootstrap_auc_ci(y_oof, prob, n_boot=2000, seed=SEED)
        rows.append({'cohort': 'PUC', 'model': NAME_MAP[m],
                     'OOF_AUC': met['AUC'],
                     'OOF_AUC_CI_low': auc_lo, 'OOF_AUC_CI_high': auc_hi,
                     'OOF_best_thr': met['Threshold'],
                     'OOF_Recall': met['Recall'], 'OOF_Specificity': met['Specificity'],
                     'OOF_PPV': met['PPV'], 'OOF_F2': met['F2'],
                     'TP': met['TP'], 'FP': met['FP'],
                     'FN': met['FN'], 'TN': met['TN'],
                     'OOF_n': n_oof, 'OOF_pos': int(y_oof.sum())})
    df_rows = pd.DataFrame(rows)
    sel, trace = select_by_rule(df_rows)
    for line in trace:
        print('  ' + line)

    out_rows = df_rows.round({'OOF_AUC': 4, 'OOF_best_thr': 2, 'OOF_Recall': 4,
                              'OOF_Specificity': 4, 'OOF_PPV': 4, 'OOF_F2': 4})
    out_rows.to_csv(os.path.join(OUT_DIR, 'oof_metrics_PUC.csv'),
                    index=False, encoding='utf-8-sig')
    pd.DataFrame([{'step': i + 1, 'detail': t} for i, t in enumerate(trace)]
                 + [{'step': 0,
                     'detail': 'selected_model=%s; oof_threshold=%.2f; '
                               'rule=recall>=%.2f→maxF2→minFN→maxSpec'
                               % (sel['model'], sel['OOF_best_thr'], RECALL_GATE)}]
                 ).to_csv(os.path.join(OUT_DIR, 'oof_selection_PUC.csv'),
                          index=False, encoding='utf-8-sig')
    pd.DataFrame(fold_records).to_csv(
        os.path.join(OUT_DIR, 'oof_fold_features_PUC.csv'),
        index=False, encoding='utf-8-sig')
    pd.DataFrame(fold_excl).to_csv(
        os.path.join(OUT_DIR, 'oof_fold_exclusions.csv'),
        index=False, encoding='utf-8-sig')
    # 每折 LASSO 特征数汇总
    fr = pd.DataFrame(fold_records)
    n_sel = fr.groupby('fold')['selected'].sum().astype(int)
    print('\n折内 LASSO 特征数: ' + ', '.join('fold%d=%d' % (k, v) for k, v in n_sel.items()))
    print('完成。输出目录 %s | 日志 %s' % (OUT_DIR, log_path))


if __name__ == '__main__':
    main()
