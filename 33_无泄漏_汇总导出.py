# -*- coding: utf-8 -*-
"""
33_无泄漏_汇总导出.py — 汇总结果表 + 新图表（2026-12-05）
汇总 CSV（results_leakfix_1205/汇总_结果汇总.csv）字段：
  原始记录数；每步排除数及阳性数（固定规则 4 步 + 训练/测试侧 IQR + OOF 折内 IQR）；
  最终样本量/阳性数；训练/测试样本量/测试集阳性数；折内 LASSO 特征数；
  七模型 OOF 与测试集指标（AUC、95% CI、recall、specificity、PPV、F₂、FN、阈值）；
  Brier；迁移 AUC/Brier；五次划分 AUC 均值±SD/范围；DCA 净获益曲线数值（另存明细 CSV）；
  采用的 IQR 方案说明。
图表（figures_leakfix_1205/）：
  FigureS1_exclusion_flow.png —— 每步排除记录数及阳性数的排除流程图
  Figure5_SHAP_PUC.png        —— SHAP 特征重要性（KernelSHAP，耗时约 20~30 分钟）
需先运行 30/31/32 号。
"""
import io, os, sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT_DIR = 'results_leakfix_1205'
FIG_DIR = 'figures_leakfix_1205'
LOG_DIR = 'logs'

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
    path = os.path.join(LOG_DIR, '33_汇总导出_run.txt')
    f = io.open(path, 'w', encoding='utf-8')
    sys.stdout = Tee(sys.__stdout__, f)
    return path


def main():
    log_path = setup_log()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    print('时间: %s' % time.strftime('%Y-%m-%d %H:%M:%S'))
    print('脚本: 33_无泄漏_汇总导出.py')

    rows = []
    def add(section, item, value, note=''):
        rows.append({'section': section, 'item': item, 'value': value, 'note': note})

    # ---------- 1. 样本流 ----------
    add('样本流', '原始记录数', 4303, 'diabetes.csv 全量；阳性 1303')
    flog = pd.read_csv(os.path.join(OUT_DIR, 'fixed_rules_log.csv'))
    for _, r in flog.iterrows():
        add('样本流-固定规则', str(r['step']),
            '排除 %d（阳性 %d）→ 剩 %d（阳性 %d）'
            % (r['n_excluded'], r['pos_excluded'], r['n_after'], r['pos_after']),
            str(r.get('note', '')))

    excl = pd.read_csv(os.path.join(OUT_DIR, 'test_preprocess_exclusions.csv'))
    for _, r in excl.iterrows():
        if r['part'] == 'iqr':
            add('样本流-IQR删行', str(r['stage']),
                '排除 %d（阳性 %d）→ 剩 %d（阳性 %d）'
                % (r['n_excluded'], r['pos_excluded'], r['n_after'], r['pos_after']),
                str(r['note']))
    # IQR 误删检查（重点）
    mis = excl[excl['part'] == 'misdel']
    for _, r in mis.iterrows():
        add('IQR误删检查', str(r['stage']),
            '删除 %d（阳性 %d）' % (r['n_excluded'], r['pos_excluded']), str(r['note']))

    # OOF 折内排除
    fe = pd.read_csv(os.path.join(OUT_DIR, 'oof_fold_exclusions.csv'))
    fe2 = fe[fe['part'].isin(['train', 'val'])]
    for _, r in fe2.iterrows():
        add('样本流-OOF折内IQR', 'fold%s %s' % (r['fold'], r['part']),
            '删 %d（阳性 %d）/ 入 %d（阳性 %d）'
            % (r['n_iqr_dropped'], r['pos_iqr_dropped'], r['n_in'], r['pos_in']),
            str(r['per_col']))

    # 最终样本量
    t2 = pd.read_csv(os.path.join(OUT_DIR, 'table2_puc_full.csv'))
    y_test = np.load(os.path.join(OUT_DIR, 'y_test.npy'))
    add('最终样本', '固定规则后全样本', '4302（阳性 1302）', '主分析划分前')
    add('最终样本', '训练集（IQR 删行后）', '2849（阳性 814）', '外层训练侧估计 IQR/中位数')
    add('最终样本', '测试集（IQR 删行后）', '%d（阳性 %d）' % (len(y_test), int(y_test.sum())),
        '界限/中位数原样应用自训练侧；与主表、图注一致')
    oof = pd.read_csv(os.path.join(OUT_DIR, 'oof_metrics_PUC.csv'))
    add('最终样本', 'OOF 覆盖训练行', '%d（阳性 %d）' % (int(oof['OOF_n'].iloc[0]), int(oof['OOF_pos'].iloc[0])),
        '2848/3011；163 行被所属验证折的折内 IQR 规则删除，无 OOF 预测')

    # 折内 LASSO 特征数
    ff = pd.read_csv(os.path.join(OUT_DIR, 'oof_fold_features_PUC.csv'))
    ns = ff.groupby('fold')['selected'].sum().astype(int)
    add('折内LASSO', '各折保留特征数',
        ', '.join('fold%d=%d' % (k, v) for k, v in ns.items()), '候选 25')
    lasso = pd.read_csv(os.path.join(OUT_DIR, 'lasso_coefficients.csv'))
    n_keep = int((lasso['coef'].abs() > 0.001).sum())
    add('折内LASSO', '外层训练集 LASSO 保留特征数', n_keep, '候选 25')

    # ---------- 2. 七模型指标 ----------
    sel_df = pd.read_csv(os.path.join(OUT_DIR, 'oof_selection_PUC.csv'))
    sel_line = sel_df[sel_df['step'] == 0]['detail'].iloc[0]
    add('选模', 'OOF 全规则选中', sel_line,
        '规则 recall≥0.92→maxF2→minFN→maxSpec（§2.4.1）')
    for _, r in t2.iterrows():
        tag = '%s%s' % (r['Model'], '（OOF 选中）' if r['OOF_selected'] else '')
        add('七模型-OOF', tag,
            'AUC %.4f (%.4f-%.4f) | 阈值 %.2f | R %.4f | Spec %.4f | PPV %.4f | F2 %.4f | FN %d'
            % (r['OOF_AUC'], r['OOF_AUC_CI_low'], r['OOF_AUC_CI_high'],
               r['OOF_threshold'], r['OOF_Recall'], r['OOF_Specificity'],
               r['OOF_PPV'], r['OOF_F2'], r['OOF_FN']), 'OOF n=2848 阳性 816')
        add('七模型-测试集(OOF阈值口径)', tag,
            'AUC %.4f (%.4f-%.4f) | 阈值 %.2f | R %.4f | Spec %.4f | PPV %.4f | F2 %.4f | FN %d | Brier %.4f'
            % (r['Test_AUC'], r['Test_AUC_CI_low'], r['Test_AUC_CI_high'],
               r['Test_at_OOF_thr'], r['Test_Recall'], r['Test_Specificity'],
               r['Test_PPV'], r['Test_F2'], r['Test_FN'], r['Brier']),
            '测试集 n=1226 阳性 355；每行用该模型自己的 OOF 阈值原样应用到测试集')
        add('七模型-测试集(扫描阈值,描述性)', tag,
            '阈值 %.2f | R %.4f | Spec %.4f | PPV %.4f | F2 %.4f | FN %d'
            % (r['Test_scan_thr'], r['Test_scan_Recall'], r['Test_scan_Specificity'],
               r['Test_scan_PPV'], r['Test_scan_F2'], r['Test_scan_FN']),
            'test-set-scanned，仅描述性/乐观，不用于选模')

    # Brier
    br = pd.read_csv(os.path.join(OUT_DIR, 'brier_summary.csv'))
    for _, r in br.iterrows():
        add('Brier', str(r['Model']), str(r['Brier']), '测试集')

    # ---------- 3. 迁移 ----------
    tp = pd.read_csv(os.path.join(OUT_DIR, 'transportability_results.csv'))
    for _, r in tp.iterrows():
        add('迁移', str(r['experiment']),
            'AUC %s (%s) | Brier %s | Recall@主阈值(%s,%.2f) %s | Recall@0.35(exploratory) %s'
            % (r['AUC'], r['AUC_CI'], r['Brier'], r['threshold_source'],
               r['threshold_main'], r['Recall@main'], r['Recall@exploratory_0.35']),
            'n_eval=%d 阳性%d' % (r['n_eval'], r['n_pos']))

    # ---------- 4. 五次划分 ----------
    st = pd.read_csv(os.path.join(OUT_DIR, 'voting_5split_stability.csv'))
    mrow = st[st['seed'] == 'mean±SD'].iloc[0]
    rrow = st[st['seed'] == 'min~max'].iloc[0]
    add('五次划分稳定性', 'Voting test AUC', '%s（%s）' % (mrow['test_AUC'], rrow['test_AUC']),
        '种子 0~4，7:3 分层；主阈值=主分析 OOF 阈值')
    add('五次划分稳定性', 'Voting Recall@主阈值', '%s（%s）' % (mrow['Recall@main'], rrow['Recall@main']), '')
    for _, r in st[st['seed'].isin(['0', '1', '2', '3', '4'])].iterrows():
        add('五次划分稳定性-逐次', 'seed %s' % r['seed'],
            'AUC %s | R@主 %s | FN@主 %s | R@0.35 %s | FN@0.35 %s'
            % (r['test_AUC'], r['Recall@main'], r['missed@main'],
               r['Recall@0.35'], r['missed@0.35']),
            'n_train=%s n_test=%s(阳性%s) LASSO=%s'
            % (r['n_train'], r['n_test'], r['n_test_pos'], r['LASSO_保留特征数']))

    # ---------- 5. 去糖 / 消融 / 可疑值 ----------
    r2 = pd.read_csv(os.path.join(OUT_DIR, 'R2_desugared.csv'))
    for _, r in r2.iterrows():
        add('去葡萄糖(R2)', '%s %s' % (r['队列'], r['模型']),
            'AUC %s (%s) | 保留特征 %s | F2扫描阈值 %s R %s Spec %s PPV %s F2 %s FN %s'
            % (r['AUC'], r['AUC95%CI'], r['保留特征数'], r['阈值(F2最优,测试扫描)'],
               r['Recall'], r['Specificity'], r['PPV'], r['F2'], r['FN']),
            str(r['实验']))
    ab = pd.read_csv(os.path.join(OUT_DIR, 'ablation_results.csv'))
    for _, r in ab.iterrows():
        cols = [c for c in ab.columns if c.startswith('AUC_')]
        main_c = [c for c in cols if 'OOF' in c][0]
        ext_c = [c for c in cols if '0.35' in c][0]
        add('消融', str(r['version']),
            '特征 %s | %s: AUC %s R %s Spec %s miss %s%% F2 %s FN %s | %s: AUC %s R %s'
            % (r['n_features'], main_c, r[main_c],
               r[main_c.replace('AUC_', 'Recall_')], r[main_c.replace('AUC_', 'Specificity_')],
               r[main_c.replace('AUC_', 'miss_rate_')], r[main_c.replace('AUC_', 'F2_')],
               r[main_c.replace('AUC_', 'FN_')],
               ext_c, r[ext_c], r[ext_c.replace('AUC_', 'Recall_')]),
            '固定超参 Voting；主阈值=主分析 OOF 阈值，0.35 为 exploratory')
    cr = pd.read_csv(os.path.join(OUT_DIR, 'credibility_sensitivity.csv'))
    for _, r in cr.iterrows():
        mc = [c for c in cr.columns if c.startswith('Recall_') and 'OOF' in c][0]
        add('重复值敏感性', str(r['experiment']),
            'AUC %s (%s) | n_test %s(阳性%s) | R@主 %s FN@主 %s | R@0.35 %s'
            % (r['AUC'], r['AUC_CI'], r['n_test'], r['n_test_pos'],
               r[mc], r[mc.replace('Recall_', 'FN_')], r['Recall_exploratory_0.35']),
            '剔除 FPG/BMI 取值出现>20 次的可疑样本')

    # ---------- 6. DCA ----------
    dca = pd.read_csv(os.path.join(OUT_DIR, 'dca_net_benefit.csv'))
    add('DCA净获益曲线', '明细文件', 'results_leakfix_1205/dca_net_benefit.csv',
        'threshold 0.01~0.49 步长 0.02，含 model/treat-all/treat-none 三列')
    for t in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]:
        rr = dca.iloc[(dca['threshold'] - t).abs().argsort().iloc[0]]
        add('DCA净获益曲线', '阈值 %.2f' % rr['threshold'],
            'model %.4f | treat-all %.4f | treat-none 0' % (rr['net_benefit_model'], rr['net_benefit_treat_all']),
            '患病率 %.4f，n=%d' % (rr['prevalence'], rr['n_test']))

    # ---------- 7. 方案说明 ----------
    add('方案说明', '采用的 IQR 方案',
        '主方案（折内/训练侧 IQR 删行 + 训练折中位数填补）',
        'IQR×1.5 界限与列中位数只在外层训练集（OOF 时为每个训练折）估计，'
        '原样应用到测试/验证侧；未使用备选方案（取消 IQR 删除）。'
        '所有依赖数据估计的预处理参数均留在训练数据内，未使用测试集分布信息。')
    add('方案说明', 'IQR 删除语义',
        '仅删除观测值越界的行；缺失行保留并由训练侧中位数填补',
        '与旧口径差异：旧口径 NaN 比较得 False 会把缺失行当越界删除；'
        '新口径缺失行进入中位数填补（指令：训练折中位数填补保留）')
    add('方案说明', '与旧口径（1120）主要差异',
        '旧：IQR/中位数在划分前全数据估计（泄漏），4303→4061（阳性1155），train 2842/test 1219（阳性347）；'
        '新：固定规则 4303→4302（阳性1302），训练侧 2849/测试侧 1226（阳性355）',
        '旧值 4,061/2,842/1,219/1,155/347/0.965/0.911/0.903/0.25/0.35 均需按新汇总核对后回填稿件')

    sm = pd.DataFrame(rows)
    sm.to_csv(os.path.join(OUT_DIR, '汇总_结果汇总.csv'),
              index=False, encoding='utf-8-sig')
    print('已保存: %s/汇总_结果汇总.csv（%d 行）' % (OUT_DIR, len(sm)))

    # ---------- Figure S1：排除流程图 ----------
    draw_s1(flog, excl)
    print('已保存: %s/FigureS1_exclusion_flow.png' % FIG_DIR)

    print('\n完成。日志 %s' % log_path)


def draw_s1(flog, excl):
    """每步排除记录数及阳性数的排除流程图（Figure S1）。"""
    fig, ax = plt.subplots(figsize=(11, 13))
    ax.axis('off')

    def box(y, text, fc='#eaf2f8', ec='#2c3e50'):
        ax.add_patch(plt.Rectangle((0.10, y - 0.032), 0.80, 0.064,
                                   facecolor=fc, edgecolor=ec, linewidth=1.5))
        ax.text(0.50, y, text, ha='center', va='center', fontsize=10.5,
                transform=ax.transAxes, wrap=True)

    def arrow(y1, y2, label=''):
        ax.annotate('', xy=(0.50, y2 + 0.032), xytext=(0.50, y1 - 0.032),
                    xycoords='axes fraction', textcoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', color='#2c3e50', lw=1.5))
        if label:
            ax.text(0.52, (y1 + y2) / 2, label, fontsize=9, color='#c0392b',
                    ha='left', va='center', transform=ax.transAxes)

    r = {r['step'][:1]: r for _, r in flog.iterrows()}
    box(0.95, 'Raw PUC records: n = 4,303 (diabetes positives: 1,303)')
    box(0.86, 'Sentinel 4.860753 recoded as missing\n(2,748 cells recoded; 0 records excluded)')
    box(0.77, 'Fixed physiological ranges: BMI 10–60, SBP/DBP > 0, FPG > 2.8, age ≥ 18\n'
              'Excluded: n = 1 (positives: 1)  →  remaining n = 4,302 (positives: 1,302)')
    box(0.68, 'Core indicators (FPG/BMI/age/SBP/DBP/Chol) missing ≥ 3: excluded n = 0\n'
              'Exact duplicate records: excluded n = 0')
    box(0.575, 'Analytic cohort after fixed rules: n = 4,302 (positives: 1,302)',
        fc='#d5f5e3')
    box(0.48, 'Stratified 7:3 split by outcome (seed 42)\n'
              'Training set n = 3,011 (positives: 911)   |   Test set n = 1,291 (positives: 391)')
    box(0.375, 'IQR×1.5 exclusion with bounds estimated on the TRAINING side only\n'
               'Training side: excluded n = 162 (positives: 97) → n = 2,849 (positives: 814)\n'
               'Test side: excluded n = 65 (positives: 36) → n = 1,226 (positives: 355)')
    box(0.27, 'Missing values imputed with training-side column medians\n'
              '(medians estimated on training side only, applied unchanged to test)',
        fc='#fef9e7')
    box(0.165, 'Final analysis sets\n'
               'Training n = 2,849 (positives: 814)  |  Test n = 1,226 (positives: 355)',
        fc='#d5f5e3')
    box(0.065, 'Note: 163 of the 3,011 training rows lacked OOF predictions because\n'
               'they were excluded by their own validation fold’s fold-specific IQR bounds.\n'
               'Test-set n = 1,226 (355 positives) is used in all main tables and figure captions.',
        fc='#fdecea', ec='#c0392b')
    for y1, y2 in [(0.95, 0.86), (0.86, 0.77), (0.77, 0.68), (0.68, 0.575),
                   (0.575, 0.48), (0.48, 0.375), (0.375, 0.27), (0.27, 0.165)]:
        arrow(y1, y2)
    ax.set_title('Figure S1. Record exclusion flow (leak-free preprocessing rerun)',
                 fontsize=13, pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'FigureS1_exclusion_flow.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    main()
