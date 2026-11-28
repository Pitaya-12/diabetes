# -*- coding: utf-8 -*-
"""
27_导出投稿图表.py — 生成 PeerJ 投稿所需的全部图片与表格文件
输出目录：D:\\竞赛\\小论文\\反馈261122\\反馈261122\\论文图表\\（与最终稿同路径）

图片（300 dpi，每个图一个独立文件，文件名含编号）：
  Figure 1.png ~ Figure 5.png、Figure S1.png
  复制自 投稿论文与材料\\PeerJ_submission\\PeerJ_submission\\（11-20 终版：
  图2 含 A/B 字母分图标签、柱序与最终稿图题一致；图内阈值标注由最终稿图题说明）。

表格（docx，单页可容纳 8.5"x11"、1" 页边距；列标题含单位；表下脚注释义缩写）：
  Table 1~6、Table S1、Table S3、Table S4（S2 = MICE 已按修改清单删除，保留缺号）

口径（与《学生提交前确认清单》第二节一致）：
  · 选中模型行（Pima Stacking / PUC Voting）的操作指标 = OOF 阈值处指标；
  · 其余模型行 = 测试集扫描阈值处指标（描述性、乐观，仅作比较，不用于选模）；
  · 所有数值动态读取 results_*，脚本内带断言与论文数字核对。
"""
import os
import shutil
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

BASE = os.path.dirname(os.path.abspath(__file__))
SRC_FIG = r'D:\竞赛\小论文\投稿论文与材料\PeerJ_submission\PeerJ_submission'
OUT = r'D:\竞赛\小论文\反馈261122\反馈261122\论文图表'
os.makedirs(OUT, exist_ok=True)

# ============================================================
# 一、图片：复制终版 6 张图
# ============================================================
FIG_MAP = {
    'Figure1.png': 'Figure 1.png',
    'Figure2.png': 'Figure 2.png',
    'Figure3.png': 'Figure 3.png',
    'Figure4.png': 'Figure 4.png',
    'Figure5.png': 'Figure 5.png',
    'FigureS1.png': 'Figure S1.png',
}
print('== 图片 ==')
for src, dst in FIG_MAP.items():
    s = os.path.join(SRC_FIG, src)
    d = os.path.join(OUT, dst)
    assert os.path.exists(s), '缺少图片: %s' % s
    shutil.copy2(s, d)
    print('  %s -> %s' % (src, dst))

# ============================================================
# 二、工具函数：读数、格式化、写 docx 表格
# ============================================================
def f3(x):   # 3 位小数
    return '%.3f' % float(x)

def f1p(x):  # 百分比 1 位小数（输入为 0~1）
    return '%.1f' % (float(x) * 100)

def f1(x):
    return '%.1f' % float(x)


def build_table_docx(path, title, headers, rows, note, bold_rows=(),
                     font_size=8.5, col_widths=None, header_rows=1):
    """PeerJ 表格：表题在上，表格居中，Note 脚注在下。"""
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = sec.bottom_margin = Inches(1)
    sec.left_margin = sec.right_margin = Inches(1)
    style = doc.styles['Normal']
    style.font.name = 'Times New Roman'
    style.font.size = Pt(font_size)

    p = doc.add_paragraph()
    run = p.add_run(title)
    run.bold = True
    run.font.size = Pt(font_size + 0.5)

    n_cols = len(headers[0])
    table = doc.add_table(rows=0, cols=n_cols)
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for hr in headers:
        cells = table.add_row().cells
        for j, h in enumerate(hr):
            cells[j].text = ''
            run = cells[j].paragraphs[0].add_run(h)
            run.bold = True
            run.font.size = Pt(font_size)
    for i, row in enumerate(rows):
        cells = table.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = ''
            run = cells[j].paragraphs[0].add_run(str(v))
            run.font.size = Pt(font_size)
            if i in bold_rows:
                run.bold = True
    if col_widths:
        for j, w in enumerate(col_widths):
            for row in table.rows:
                row.cells[j].width = Inches(w)

    p = doc.add_paragraph()
    run = p.add_run(note)
    run.font.size = Pt(font_size - 0.5)
    run.italic = False
    doc.save(path)
    print('  已保存 %s' % os.path.basename(path))


# ============================================================
# 三、读取结果文件
# ============================================================
t1 = pd.read_csv(os.path.join(BASE, 'results_rerun_1120', 'table1_pima_full.csv'))
t2 = pd.read_csv(os.path.join(BASE, 'results_rerun_1120', 'table2_puc_full.csv'))
m1 = pd.read_csv(os.path.join(BASE, 'results_rerun_1120', 'metrics_at_oof_thr_Pima.csv'))
m2 = pd.read_csv(os.path.join(BASE, 'results_rerun_1120', 'metrics_at_oof_thr_PUC.csv'))
abl = pd.read_csv(os.path.join(BASE, 'results_ablation', 'ablation_results.csv'))
r2 = pd.read_csv(os.path.join(BASE, 'results_extra', 'R2_desugared_sensitivity.csv'))
oof_puc = pd.read_csv(os.path.join(BASE, 'results_extra', 'OOF_select_1120', 'oof_metrics_PUC.csv'))
oof_pima = pd.read_csv(os.path.join(BASE, 'results_extra', 'OOF_select_1120', 'oof_metrics_Pima.csv'))
risk_pima = pd.read_csv(os.path.join(BASE, 'results_extra', 'R8_risk.csv'))
risk_puc = pd.read_csv(os.path.join(BASE, 'results_china', 'risk_stratification.csv'))
freq = pd.read_csv(os.path.join(BASE, 'results_credibility', 'table_S2_frequent_values.csv'))

# 选中行的 OOF 阈值指标
s1 = m1[m1['Model'] == 'Stacking'].iloc[0]
s2 = m2[m2['Model'] == 'Voting'].iloc[0]

# —— 断言：与最终稿正文引用值一致 ——
assert abs(s1['Recall'] - 0.9753) < 5e-4 and abs(s1['Specificity'] - 0.4667) < 5e-4
assert abs(s1['PPV'] - 0.4969) < 5e-4 and abs(s1['F2'] - 0.8178) < 5e-3 and int(s1['Missed']) == 2
assert abs(s2['Recall'] - 0.9366) < 5e-4 and abs(s2['Specificity'] - 0.8463) < 5e-4
assert abs(s2['PPV'] - 0.7081) < 5e-4 and abs(s2['F2'] - 0.8798) < 5e-3 and int(s2['Missed']) == 22
assert abs(t1.loc[t1['OOF_selected'] == True, 'AUC'].iloc[0] - 0.8421) < 5e-4
assert abs(t2.loc[t2['OOF_selected'] == True, 'AUC'].iloc[0] - 0.9647) < 5e-4

NOTE_STD = ('Note. Rows are ordered by out-of-fold (OOF) F₂, the criterion used for model '
            'selection (Section 2.4.1). Operating-point metrics for the selected model (marked †) '
            'were calculated using thresholds derived from out-of-fold predictions (Pima stacking: '
            '0.20; PUC voting: 0.25). For the remaining models, operating-point metrics were obtained '
            'at test-set-scanned F₂-optimal thresholds (scanned from 0.10 to 0.70 in steps of 0.05); '
            'metrics based on test-set-scanned thresholds are descriptive and optimistic and were not '
            'used for primary model selection or inference. Full performance of all models at '
            'out-of-fold thresholds, with confusion matrices, is given in Supplemental Table S3. '
            'AUC, area under the receiver-operating-characteristic curve; PPV, positive predictive '
            'value; F₂, F-measure that weights recall twice as heavily as precision.')

# ============================================================
# 四、Table 1 —— Pima 七模型对比
# ============================================================
print('== 表格 ==')
rows1 = []
order1 = t1.sort_values('OOF_F2', ascending=False)
for _, r in order1.iterrows():
    sel = bool(r['OOF_selected'])
    if sel:
        o, thr = s1, float(s1['OOF_threshold'])      # 选中行：OOF 阈值口径
    else:
        o, thr = r, float(r['Test_threshold'])        # 其余行：测试集扫描口径
        o = {'Recall': r['Recall'], 'Specificity': r['Specificity'],
             'PPV': r['PPV'], 'F2': r['Test_F2'], 'Missed': r['Missed']}
    rows1.append([
        ('%s †' % r['Model']) if sel else r['Model'],
        f3(r['OOF_F2']), ('%.2f' % thr),
        f3(r['AUC']), f1p(o['Recall']), f1p(o['Specificity']),
        f1p(o['PPV']), f3(o['F2']), str(int(o['Missed'])),
    ])
build_table_docx(
    os.path.join(OUT, 'Table 1.docx'),
    'Table 1. Model performance comparison on the Pima Indian cohort.',
    [['Model', 'Out-of-fold F₂', 'Threshold', 'AUC', 'Recall (%)', 'Specificity (%)',
      'PPV (%)', 'F₂', 'Missed diagnoses (n)']],
    rows1,
    'Note. The Pima test set contained 231 records, of which 81 were positive. ' + NOTE_STD[6:],
    bold_rows=(0,), font_size=8.5)

# ============================================================
# 五、Table 2 —— PUC 七模型对比
# ============================================================
rows2 = []
order2 = t2.sort_values('OOF_F2', ascending=False)
for _, r in order2.iterrows():
    sel = bool(r['OOF_selected'])
    if sel:
        o, thr = s2, float(s2['OOF_threshold'])
    else:
        o, thr = r, float(r['Test_threshold'])
        o = {'Recall': r['Recall'], 'Specificity': r['Specificity'],
             'PPV': r['PPV'], 'F2': r['Test_F2'], 'Missed': r['Missed']}
    rows2.append([
        ('%s †' % r['Model']) if sel else r['Model'],
        f3(r['OOF_F2']), ('%.2f' % thr),
        f3(r['AUC']), f1p(o['Recall']), f1p(o['Specificity']),
        f1p(o['PPV']), f3(o['F2']), str(int(o['Missed'])),
    ])
build_table_docx(
    os.path.join(OUT, 'Table 2.docx'),
    'Table 2. Model performance comparison on the provenance-unverified public clinical cohort (PUC).',
    [['Model', 'Out-of-fold F₂', 'Threshold', 'AUC', 'Recall (%)', 'Specificity (%)',
      'PPV (%)', 'F₂', 'Missed diagnoses (n)']],
    rows2,
    'Note. The PUC test set contained 1,219 records, of which 347 were positive. ' + NOTE_STD[6:] +
    ' Paired bootstrap comparisons among the three leading models are reported in Section 3.2.2. '
    'The voting-ensemble AUC is a nominal ceiling; its glucose-excluded estimate is 0.911 (Table 6).',
    bold_rows=(0,), font_size=8.5)

# ============================================================
# 六、Table 3 —— 两队列最优模型对比（操作点 = OOF 阈值口径）
# ============================================================
auc_p, auc_c = 0.842, 0.965
rows3 = [
    ['AUC', f3(auc_p), f3(auc_c), '+0.123'],
    ['AUC 95% CI', '0.790–0.891', '0.955–0.973', '—'],
    ['Recall (%)', f1p(s1['Recall']), f1p(s2['Recall']), '−3.8 pp'],
    ['Specificity (%)', f1p(s1['Specificity']), f1p(s2['Specificity']), '+37.9 pp'],
    ['PPV (%)', f1p(s1['PPV']), f1p(s2['PPV']), '+21.1 pp'],
    ['F₂ score', f3(s1['F2']), f3(s2['F2']), '+0.062'],
    ['Missed-diagnosis rate (%)',
     '%s (%d of 81)' % (f1p(int(s1['Missed']) / 81), int(s1['Missed'])),
     '%s (%d of 347)' % (f1p(int(s2['Missed']) / 347), int(s2['Missed'])),
     '+3.8 pp (worse)'],
]
build_table_docx(
    os.path.join(OUT, 'Table 3.docx'),
    'Table 3. Performance comparison of the optimal models on the two cohort datasets.',
    [['Evaluation indicator', 'Pima cohort (Stacking)', 'PUC cohort (Voting)', 'Difference']],
    rows3,
    'Note. Operating-point rows (recall through missed-diagnosis rate) are calculated at the '
    'out-of-fold-derived thresholds (Pima stacking 0.20; PUC voting 0.25). Differences are expressed '
    'in percentage points (pp) for proportion-type indicators and as absolute differences for AUC and '
    'F₂. No statistical hypothesis test such as the DeLong test was performed, since the DeLong test '
    'requires correlated ROC curves from a single dataset. Cross-cohort differences are purely '
    'descriptive. The public-cohort figure is a nominal ceiling; its glucose-excluded estimate is '
    '0.911 (Section 3.6.3). Performance comparison is observational only, as cohorts differ in sample '
    'size, feature set and underlying population characteristics. PPV, positive predictive value; '
    'CI, confidence interval.',
    font_size=8.5)

# ============================================================
# 七、Table 4 —— 消融实验
# ============================================================
abl_name = {
    'A': 'Version A (full pipeline)',
    'B': 'Version B (no feature engineering)',
    'C': 'Version C (no LASSO screening)',
    'D': 'Version D (baseline)',
}
abl_flag = {'A': ('Yes', 'Yes'), 'B': ('No', 'Yes'), 'C': ('Yes', 'No'), 'D': ('No', 'No')}
rows4 = []
for key in ['D', 'B', 'C', 'A']:
    r = abl[abl['version'].str.startswith(key + ':')].iloc[0]
    fe, ls = abl_flag[key]
    rows4.append([abl_name[key], fe, ls, str(int(r['n_features'])), f3(r['auc']),
                  f1p(r['recall']), f1p(r['specificity']), '%s%%' % f1(r['miss_rate']), f3(r['f2'])])
build_table_docx(
    os.path.join(OUT, 'Table 4.docx'),
    'Table 4. Comparison of ablation experiment results.',
    [['Experiment version', 'Feature engineering', 'LASSO screening', 'No. of features (n)',
      'AUC', 'Recall (%)', 'Specificity (%)', 'Missed-diagnosis rate (%)', 'F₂ score']],
    rows4,
    'Note. All ablation results were calculated under a unified fixed exploratory test-set-scanned '
    'threshold of 0.35; thus performance metrics cannot be directly compared with the model results '
    'presented in Table 2 (primary operating threshold 0.25). Hyperparameters were fixed across '
    'ablation groups and were not retuned for each experimental version. LASSO, least absolute '
    'shrinkage and selection operator.',
    font_size=8)

# ============================================================
# 八、Table 5 —— 四级风险分级
# ============================================================
tier_order = ['低风险', '中风险', '高风险', '极高风险']
tier_en = ['Low risk', 'Moderate risk', 'High risk', 'Very high risk']
rows5 = []
n_puc = len(risk_puc)
for tk, te in zip(tier_order, tier_en):
    g = risk_puc[risk_puc['风险等级'] == tk]
    n_p, prev_p = len(g), float(g['实际'].mean())
    r = risk_pima[risk_pima['风险等级'] == tk].iloc[0]
    n_m = int(r['人数'])
    rows5.append([te, str(n_p), '%.1f%%' % (100 * n_p / n_puc), '%.1f%%' % (100 * prev_p),
                  str(n_m), str(r['占比']), str(r['实际患病率'])])
assert sum(int(r['人数']) for _, r in risk_pima.iterrows()) == 231
build_table_docx(
    os.path.join(OUT, 'Table 5.docx'),
    'Table 5. Risk classification and prevalence statistics in the two cohorts.',
    [['Risk level', 'PUC n (n)', 'PUC proportion (%)', 'PUC prevalence (%)',
      'Pima n (n)', 'Pima proportion (%)', 'Pima prevalence (%)']],
    rows5,
    'Note. The four-level risk stratification cut-offs are empirically predefined fixed probability '
    'thresholds (low risk < 0.25; moderate risk 0.25–0.50; high risk 0.50–0.75; very high risk ≥ 0.75) '
    'and were not derived from decision-curve-based optimal thresholds. Prevalence is the observed '
    'proportion of prevalent diabetes within each tier. Risk tiers were built on the held-out test '
    'sets (PUC: n = 1,219; Pima: n = 231) and have not been externally validated. This stratification '
    'serves only for methodological exploration and cannot be used as clinical diagnostic criteria.',
    font_size=8.5)

# ============================================================
# 九、Table 6 —— 去血糖派生特征敏感性
# ============================================================
rows6 = []
for _, r in r2.iterrows():
    model = 'Voting' if r['模型'] == 'Voting' else 'XGBoost'
    rows6.append([model, r['队列'], str(int(r['保留特征数'])), '%.2f' % r['阈值(F2最优)'],
                  '%s (%s)' % (f3(r['AUC']), r['AUC95%CI'].replace('-', '–')),
                  f1p(r['Recall']), f1p(r['Specificity']), f1p(r['PPV']), f3(r['F2'])])
build_table_docx(
    os.path.join(OUT, 'Table 6.docx'),
    'Table 6. Sensitivity analysis after removal of all glucose-derived predictors.',
    [['Model', 'Cohort', 'Predictors retained (n)', 'Threshold', 'AUC (95% CI)',
      'Recall (%)', 'Specificity (%)', 'PPV (%)', 'F₂']],
    rows6,
    'Note. Glucose, the glucose–BMI interaction term, the insulin–glucose ratio, fasting plasma '
    'glucose and the metabolic risk score were removed before screening; screening was then repeated '
    'on the reduced candidate set. Each model is reported at its own F₂-optimal threshold. Operating-'
    'point metrics in this sensitivity analysis were derived from exploratory test-set threshold '
    'scans and are descriptive only. The Pima row uses XGBoost, the same algorithm as the '
    'full-feature comparison, so that the optimal-model designation does not affect the contrast. '
    'Per-model true-positive, false-positive, false-negative and true-negative counts for these '
    'sensitivity fits are provided in the archived analysis outputs (release v1.1.2). BMI, body mass '
    'index; PPV, positive predictive value; CI, confidence interval.',
    font_size=8)

# ============================================================
# 十、Table S1 —— 重复离散值
# ============================================================
rows_s1 = []
for _, r in freq.iterrows():
    ind = str(r.iloc[0])
    val = r.iloc[1]
    cnt = int(r.iloc[2])
    pct = r.iloc[3]
    if isinstance(val, float):
        val = ('%.1f' % val)
    rows_s1.append([ind.replace('FPG', 'FPG').replace('BMI', 'BMI'), str(val), str(cnt), str(pct)])
build_table_docx(
    os.path.join(OUT, 'Table S1.docx'),
    'Table S1. Most frequently repeated discrete fasting plasma glucose (FPG) and body mass index '
    '(BMI) values in the analysed public cohort dataset.',
    [['Indicator', 'Value', 'Count (n)', '% of records (n = 4,061)']],
    rows_s1,
    'Note. Values are listed in descending order of frequency within each indicator (top ten for '
    'each). Percentages are relative to the 4,061 records retained after quality control and are '
    'therefore not comparable with counts computed on the original 4,303 records, which are not '
    'reproduced here because the source records are not redistributed (see Data Availability). '
    'FPG is expressed in mmol/L and BMI in kg/m².',
    font_size=8.5)

# ============================================================
# 十一、Table S3 —— OOF 全性能与混淆矩阵（Pima 行按 25 号修正口径）
# ============================================================
rows_s3 = []
for df in (oof_puc, oof_pima):
    for _, r in df.sort_values('OOF_F2', ascending=False).iterrows():
        rows_s3.append([r['cohort'], r['model'], '%.4f' % r['OOF_AUC'], '%.2f' % r['OOF_best_thr'],
                        f1p(r['OOF_Recall']), f1p(r['OOF_Specificity']), f1p(r['OOF_PPV']),
                        '%.4f' % r['OOF_F2'], str(int(r['TP'])), str(int(r['FP'])),
                        str(int(r['FN'])), str(int(r['TN']))])
build_table_docx(
    os.path.join(OUT, 'Table S3.docx'),
    'Table S3. Full out-of-fold performance and confusion matrices of all seven machine-learning '
    'models in both training sets.',
    [['Cohort', 'Model', 'OOF AUC', 'OOF threshold', 'Recall (%)', 'Specificity (%)',
      'PPV (%)', 'OOF F₂', 'TP (n)', 'FP (n)', 'FN (n)', 'TN (n)']],
    rows_s3,
    'Note. Predictions are out-of-fold within each training set (PUC n = 2,842; Pima n = 537), so '
    'every metric is computed on held-out observations and no test-set record enters this table. '
    'Rows are ordered by out-of-fold F₂, the model-selection criterion of Section 2.4.1. '
    'Confusion-matrix cells are counts at the out-of-fold threshold. AUC, area under the '
    'receiver-operating-characteristic curve; OOF, out-of-fold; PPV, positive predictive value; '
    'TP/FP/FN/TN, true/false positives and negatives.',
    font_size=8)

# ============================================================
# 十二、Table S4 —— 两队列基线特征（新建）
# ============================================================
pima = pd.read_csv(os.path.join(BASE, 'pima_diabetes.csv'))
puc = pd.read_csv(os.path.join(BASE, 'chinese_clean.csv'))

# Pima：5 个零编码字段视为缺失，统计基于观测值
pima_miss = {'Glucose': 0, 'BloodPressure': 0, 'SkinThickness': 0, 'Insulin': 0, 'BMI': 0}
for k in pima_miss:
    pima_miss[k] = int((pima[k] == 0).sum())
    assert pima_miss[k] > 0


def ms(df, col, zero_missing=False, scale=1.0):
    s = df[col]
    if zero_missing:
        s = s[s != 0]
    return '%s (%s)' % (f1(s.mean() * scale), f1(s.std(ddof=1) * scale))


def ms_split(df, col, ycol, zero_missing=False, scale=1.0):
    out = []
    for v in (0, 1):
        s = df[df[ycol] == v][col]
        if zero_missing:
            s = s[s != 0]
        out.append('%s (%s)' % (f1(s.mean() * scale), f1(s.std(ddof=1) * scale)))
    return out


def npct(df, col, ycol, code):
    n_all = int((df[col] == code).sum())
    parts = []
    for v in (0, 1):
        sub = df[df[ycol] == v]
        n = int((sub[col] == code).sum())
        parts.append('%d (%.1f)' % (n, 100 * n / len(sub)))
    return ['%d (%.1f)' % (n_all, 100 * n_all / len(df))] + parts


rows_s4 = []


def add_var(label, pima_vals, puc_vals):
    """pima_vals/puc_vals: [all, no-diabetes, diabetes]"""
    rows_s4.append([label] + list(pima_vals) + list(puc_vals))


# 两队列共有变量（一行填两队列）
add_var('Age (years)',
        [ms(pima, 'Age')] + ms_split(pima, 'Age', 'Outcome'),
        [ms(puc, 'Age')] + ms_split(puc, 'Age', 'Diabetes'))
add_var('BMI (kg/m²)',
        [ms(pima, 'BMI', True)] + ms_split(pima, 'BMI', 'Outcome', True),
        [ms(puc, 'BMI')] + ms_split(puc, 'BMI', 'Diabetes'))
add_var('Diastolic blood pressure (mmHg)',
        [ms(pima, 'BloodPressure', True)] + ms_split(pima, 'BloodPressure', 'Outcome', True),
        [ms(puc, 'DBP')] + ms_split(puc, 'DBP', 'Diabetes'))

# Pima 特有变量（观测值口径）
for label, col, zm in [
    ('Pregnancies (n)', 'Pregnancies', False),
    ('Glucose, 2-h OGTT (mg/dL)', 'Glucose', True),
    ('Triceps skin thickness (mm)', 'SkinThickness', True),
    ('2-h serum insulin (µU/mL)', 'Insulin', True),
    ('Diabetes pedigree function (unitless)', 'DiabetesPedigreeFunction', False),
]:
    add_var(label, [ms(pima, col, zm)] + ms_split(pima, col, 'Outcome', zm),
            ['—', '—', '—'])
add_var('Female sex (n, %)',
        ['768 (100.0)', '500 (100.0)', '268 (100.0)'], ['—', '—', '—'])
add_var('Prevalent diabetes (n, %)',
        ['268 (34.9)', '—', '—'], ['%d (%.1f)' % (int(puc['Diabetes'].sum()),
                                                   100 * puc['Diabetes'].mean()), '—', '—'])

# PUC 特有变量
puc_rows = [
    ('Systolic blood pressure (mmHg)', 'SBP', 1.0),
    ('Fasting plasma glucose (mmol/L)', 'FPG', 1.0),
    ('FFPG (mmol/L)', 'FFPG', 1.0),
    ('Total cholesterol (mmol/L)', 'Chol', 1.0),
    ('Triglycerides (mmol/L)', 'Tri', 1.0),
    ('HDL cholesterol (mmol/L)', 'HDL', 1.0),
    ('LDL cholesterol (mmol/L)', 'LDL', 1.0),
    ('ALT (U/L)', 'ALT', 1.0),
    ('BUN (mmol/L)', 'BUN', 1.0),
    ('CCR (units not documented)', 'CCR', 1.0),
]
for label, col, sc in puc_rows:
    add_var(label, ['—', '—', '—'], [ms(puc, col, scale=sc)] + ms_split(puc, col, 'Diabetes', scale=sc))

for label, col, code in [
    ('Sex, code 1 (n, %)', 'Gender', 1),
    ('Sex, code 2 (n, %)', 'Gender', 2),
    ('Smoking status, code 1 (n, %)', 'smoking', 1),
    ('Smoking status, code 2 (n, %)', 'smoking', 2),
    ('Smoking status, code 3 (n, %)', 'smoking', 3),
    ('Drinking status, code 1 (n, %)', 'drinking', 1),
    ('Drinking status, code 2 (n, %)', 'drinking', 2),
    ('Drinking status, code 3 (n, %)', 'drinking', 3),
    ('Family history of diabetes (n, %)', 'family_history', 1),
]:
    add_var(label, ['—', '—', '—'], npct(puc, col, 'Diabetes', code))

hdr1 = ['Variable', 'Pima Indian cohort (n = 768)', '', '', 'PUC (n = 4,061)', '', '']
hdr2 = ['', 'All', 'No diabetes (n = 500)', 'Diabetes (n = 268)',
        'All', 'No diabetes (n = 2,906)', 'Diabetes (n = 1,155)']
build_table_docx(
    os.path.join(OUT, 'Table S4.docx'),
    'Table S4. Baseline characteristics of the two cohorts.',
    [hdr1, hdr2], rows_s4,
    'Note. Continuous variables are summarized as mean (SD); categorical variables as n (%). '
    'For the Pima cohort, the five fields with zero-coded missing values (glucose, diastolic blood '
    'pressure, triceps skin thickness, 2-h serum insulin, BMI) were treated as missing and summaries '
    'use observed values. Pima Glucose denotes 2-hour plasma glucose during an oral glucose tolerance '
    'test (OGTT). Units follow the study text and the original dataset documentation; the PUC source '
    'release documents no units or codebook, and sex, smoking and drinking codes are therefore '
    'reported as released (Section 2.1.2). The PUC summaries describe the 4,061 records retained '
    'after quality control and median imputation (Section 2.1.2). BMI, body mass index; HDL, '
    'high-density lipoprotein; LDL, low-density lipoprotein; ALT, alanine aminotransferase; BUN, '
    'blood urea nitrogen; CCR, as released; FFPG, final fasting plasma glucose.',
    header_rows=2, font_size=7.5)

print('\n完成：%s' % OUT)
print('共 %d 个文件：%s' % (len(os.listdir(OUT)), '、'.join(sorted(os.listdir(OUT)))))
