# -*- coding: utf-8 -*-
"""
无泄漏预处理.py — PUC 队列无信息泄漏预处理共享模块（2026-12-05 修正版）
被 30~34 号脚本调用，不单独运行。

修正的泄漏（相对 qc_puc() / preprocess() / qc_full() 旧口径）：
  旧：IQR×1.5 删行与中位数填补在【全数据】上估计（划分前，含测试行），
      且五折 OOF 共用一次全量估计 → 测试集分布信息泄漏进预处理。
  新：① 固定规则（不依赖数据分布）在划分前执行；
      ② 7:3 分层划分（种子 42）后，IQR 界限与列中位数只在训练侧估计，
         原样应用到测试侧（越界删行按训练界限判定，缺失用训练中位数填补）；
      ③ 五折 OOF 时每个训练折重新估计 IQR 参数与中位数，再应用到对应验证折。

固定规则（顺序执行，划分前）：
  1) sentinel 4.860753 → 缺失（所有数值列）；
  2) 固定生理范围：BMI∈[10,60]、SBP>0、DBP>0、FPG>2.8、Age≥18
     （仅剔除观测值越界的行；缺失不因范围规则剔除，留待中位数填补）；
  3) 核心指标（FPG/BMI/Age/SBP/DBP/Chol）缺失 ≥3 项剔除；
  4) 完全重复行去重（所有列完全一致）。

数据驱动步骤（划分后，仅训练侧估计）：
  · IQR×1.5 界限（核心 6 列，q1/q3 在训练侧估计）→ 训练/测试侧删除观测值越界行
    （缺失行不删 —— 与旧口径不同：旧口径比较 NaN 得 False，会把缺失行当越界删掉；
      新口径缺失行保留并由中位数填补，IQR 删除只针对真实越界观测值）；
  · 列中位数（所有数值列，IQR 删行后的训练侧估计）→ 填补训练/测试侧缺失。

每一步记录排除记录数与其中糖尿病阳性数（exclusion_log），供汇总与 Figure S1。
"""
import numpy as np
import pandas as pd

SENTINEL = 4.860753
CORE_COLS = ['FPG', 'BMI', 'Age', 'SBP', 'DBP', 'Chol']
SEED = 42


# ============================================================
# 1. 固定规则（划分前，不依赖数据分布）
# ============================================================
def fixed_rules(df_raw):
    """固定规则四步。返回 (df, log_rows)。
    df 为固定规则后的数据（含缺失值，未填补、未做 IQR）。"""
    log_rows = []
    df = df_raw.copy()
    n0, p0 = len(df), int(df['Diabetes'].sum())
    log_rows.append({'step': '0 原始数据', 'n_excluded': 0, 'pos_excluded': 0,
                     'n_after': n0, 'pos_after': p0})

    # 1) sentinel -> 缺失
    n_sent = 0
    for col in df.columns:
        if df[col].dtype in ['float64', 'int64']:
            m = (df[col] == SENTINEL)
            n_sent += int(m.sum())
            df[col] = df[col].replace(SENTINEL, np.nan)
    log_rows.append({'step': '1 sentinel 4.860753→缺失（不删行）',
                     'n_excluded': 0, 'pos_excluded': 0,
                     'n_after': len(df), 'pos_after': int(df['Diabetes'].sum()),
                     'note': '转换 %d 个单元格' % n_sent})

    # 2) 固定生理范围（只删观测值越界行；缺失保留）
    m_obs = pd.Series(True, index=df.index)
    m_bad = pd.Series(False, index=df.index)
    rules = [('BMI', (df['BMI'] >= 10) & (df['BMI'] <= 60)),
             ('SBP', df['SBP'] > 0), ('DBP', df['DBP'] > 0),
             ('FPG', df['FPG'] > 2.8), ('Age', df['Age'] >= 18)]
    detail = []
    for col, ok in rules:
        obs = df[col].notna()
        bad = obs & (~ok)
        m_bad |= bad
        detail.append('%s:%d' % (col, int(bad.sum())))
    df = df[~m_bad].copy()
    log_rows.append({'step': '2 固定生理范围 BMI∈[10,60]/BP>0/FPG>2.8/Age≥18',
                     'n_excluded': int(m_bad.sum()),
                     'pos_excluded': int(df_raw.loc[m_bad, 'Diabetes'].sum()) if m_bad.any() else 0,
                     'n_after': len(df), 'pos_after': int(df['Diabetes'].sum()),
                     'note': '按列: ' + ', '.join(detail) + '；缺失值不因范围剔除'})

    # 3) 核心指标缺失 ≥3 剔除
    miss_cnt = df[CORE_COLS].isnull().sum(axis=1)
    m_miss = miss_cnt >= 3
    pos_miss = int(df.loc[m_miss, 'Diabetes'].sum()) if m_miss.any() else 0
    df = df[~m_miss].copy()
    log_rows.append({'step': '3 核心指标(FPG/BMI/Age/SBP/DBP/Chol)缺失≥3剔除',
                     'n_excluded': int(m_miss.sum()),
                     'pos_excluded': pos_miss,
                     'n_after': len(df), 'pos_after': int(df['Diabetes'].sum()),
                     'note': '（缺失≥3 行数）'})

    # 4) 完全重复行去重
    dup = df.duplicated(keep='first')
    pos_dup = int(df.loc[dup, 'Diabetes'].sum()) if dup.any() else 0
    df = df[~dup].copy()
    df = df.reset_index(drop=True)
    log_rows.append({'step': '4 完全重复行去重（所有列完全一致）',
                     'n_excluded': int(dup.sum()), 'pos_excluded': pos_dup,
                     'n_after': len(df), 'pos_after': int(df['Diabetes'].sum())})
    return df, log_rows


# ============================================================
# 2. 数据驱动预处理：IQR 删行 + 中位数填补（仅训练侧估计）
# ============================================================
def fit_preprocessor(df_train):
    """在训练侧估计 IQR×1.5 界限与列中位数。
    返回 dict：{'bounds': {col: (lo, hi)}, 'medians': {col: med}}"""
    bounds = {}
    for col in CORE_COLS:
        s = df_train[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        bounds[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    # IQR 删行后的训练子集上估计中位数（与旧口径顺序一致：先删后填补）
    keep = prune_mask(df_train, bounds)
    med_src = df_train[keep]
    medians = {}
    for col in df_train.columns:
        if col == 'Diabetes':
            continue
        if df_train[col].dtype in ['float64', 'int64']:
            medians[col] = float(med_src[col].median())
    return {'bounds': bounds, 'medians': medians}


def prune_mask(df, bounds):
    """True = 保留（无观测值越界）。缺失值不删。"""
    keep = pd.Series(True, index=df.index)
    for col, (lo, hi) in bounds.items():
        obs = df[col].notna()
        keep &= ~(obs & ((df[col] < lo) | (df[col] > hi)))
    return keep


def apply_preprocessor(df, prep, split_name=''):
    """按训练侧参数清洗 df：越界删行 + 中位数填补。
    返回 (df_clean, detail)。detail 含删除数、阳性数、误删检查统计。"""
    bounds, medians = prep['bounds'], prep['medians']
    keep = prune_mask(df, bounds)
    dropped = df[~keep]
    detail = {'split': split_name,
              'n_in': len(df), 'pos_in': int(df['Diabetes'].sum()),
              'n_iqr_dropped': len(dropped),
              'pos_iqr_dropped': int(dropped['Diabetes'].sum()) if len(dropped) else 0}
    # 按列统计删除数（一行可能违反多列，按首次触发列归属）
    per_col, misdel = [], []
    assigned = pd.Series(False, index=df.index)
    for col, (lo, hi) in bounds.items():
        obs = df[col].notna()
        bad = obs & ((df[col] < lo) | (df[col] > hi)) & (~assigned)
        assigned |= bad
        per_col.append('%s:%d' % (col, int(bad.sum())))
        if bad.any():
            sub = df[bad]
            misdel.append({'split': split_name, 'trigger_col': col,
                           'n_dropped': int(bad.sum()),
                           'pos_dropped': int(sub['Diabetes'].sum()),
                           # 重点检查：是否误删真实高血糖 / 高 BMI 个体
                           'n_FPG_ge_7': int((sub['FPG'] >= 7.0).sum()),
                           'n_FPG_ge_7_and_pos': int(((sub['FPG'] >= 7.0) & (sub['Diabetes'] == 1)).sum()),
                           'n_BMI_ge_28': int((sub['BMI'] >= 28).sum()),
                           'n_BMI_ge_28_and_pos': int(((sub['BMI'] >= 28) & (sub['Diabetes'] == 1)).sum()),
                           'n_high_glucose_or_bmi': int(((sub['FPG'] >= 7.0) | (sub['BMI'] >= 28)).sum())})
    detail['iqr_per_col'] = ', '.join(per_col)
    df = df[keep].copy()
    # 中位数填补（训练侧中位数，原样应用）
    for col, med in medians.items():
        if col in df.columns:
            df[col] = df[col].fillna(med)
    df = df.reset_index(drop=True)
    detail['n_out'] = len(df)
    detail['pos_out'] = int(df['Diabetes'].sum())
    return df, detail, misdel


def split_fixed(df, seed=SEED):
    """固定规则后的数据按结局 7:3 分层划分（种子 42）。"""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=0.3, random_state=seed,
                              stratify=df['Diabetes'])
    return df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)


# ============================================================
# 3. 特征工程（与主分析 add_features 完全一致，8 个构造特征）
# ============================================================
def add_features_puc(X):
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


def load_puc():
    """读取原始数据并执行固定规则。返回 (df_fixed, log_rows)。"""
    df_raw = pd.read_csv('diabetes.csv')
    return fixed_rules(df_raw)
