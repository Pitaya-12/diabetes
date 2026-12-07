# Cross-cohort evaluation of machine-learning models for prevalent diabetes identification

> Release note: v1.1.0 was deleted and is superseded by v1.1.1 (the Kaggle-derived data files were removed from the repository and its history).
> Release note v1.1.3: post-audit cleanup — MICE analysis and revision-bookkeeping scripts (7, 9, 13, 15, 17, 20–24, `results_mice/`, `results_extra/R5_pima_auc_ci.csv`) were removed to match the submitted manuscript (Table S2 is omitted), and `27_导出投稿图表.py` (submission figure/table export) was added. All numerical outputs are unchanged from v1.1.2.
> Release note v1.2.0: leak-free preprocessing rerun — scripts `30`–`35` and the shared module `无泄漏预处理.py` fix a preprocessing information leakage (IQR×1.5 exclusion bounds and median imputation were previously estimated on the full cohort before the train/test split; they are now estimated on the training side only and applied unchanged to the test side, per fold inside the OOF loop). PUC headline numbers are now those of `results_leakfix_1205/`: the out-of-fold full-rule selection picks the **stacking** ensemble (OOF F₂ 0.8711, threshold 0.25), test-set AUC 0.9554 (95% CI 0.9430–0.9672) on n = 1,226 (355 positive). Earlier outputs (`results_rerun_1120/` and before) are retained unchanged for sensitivity comparison; Pima results are unchanged.

Analysis code and data for the manuscript:
*Cross-dataset evaluation of machine-learning models for prevalent diabetes identification: ensemble selection, interpretability, and sensitivity analyses in two public datasets*
(PEERJ submission; code–text audit dated 2026-11-20)

## 1. Data files

| File | Status | Description |
| ---- | ---- | ---- |
| `pima_diabetes.csv` | included | Pima Indians Diabetes Database (768 records, 8 predictors + outcome), an unmodified public UCI benchmark |
| `diabetes.csv` | **not included** | PUC raw records (Kaggle `pkdarabi/diabetes-dataset-with-18-features`, 4,303 rows) — must be downloaded independently (dataset terms of use) |
| `chinese_clean.csv` | **not included** | PUC after quality control (4,061 rows) — regenerate locally with `build_clean.py` |
| `split_indices_seed42.csv` | included | row indices of the seed-42 7:3 stratified train/test split (integers only) |

Consistent with the manuscript's Data Availability statement, **no Kaggle-derived records are redistributed in this repository**. To reproduce the cleaned cohort:

1. Download `diabetes.csv` (4,303 rows) from Kaggle: https://www.kaggle.com/datasets/pkdarabi/diabetes-dataset-with-18-features (or `kagglehub.dataset_download("pkdarabi/diabetes-dataset-with-18-features")`)
2. Place it in the repository root and run `python build_clean.py`
3. Verify the printed SHA-256 checksums against the expected values:
   - raw `diabetes.csv` (4,303 rows): `cced15f9f4aa0cd17089a2508e321f6a556e8a08b049404c5502c80fd9dd1351`
   - rebuilt `chinese_clean.csv` (4,061 rows): `aff50167d373744c64735bd270292f28b890a3579e80b17b039d45d484dccdfd`
   - positives 1,155 (28.4%); split 2,842 train / 1,219 test

The regenerated `chinese_clean.csv` is bit-identical to the one used in the analysis (same QC code path as `2_中国数据建模.py`), and `split_indices_seed42.csv` lets you confirm your split matches exactly.

Note on the two preprocessing paths: `build_clean.py` reproduces the legacy cleaned cohort (`chinese_clean.csv`, 4,061 rows) used by scripts 1–28. The leak-free scripts 30–35 do **not** use `chinese_clean.csv`; they start from the raw `diabetes.csv` and apply `无泄漏预处理.py` (fixed physiological rules → seed-42 7:3 split → IQR bounds and medians estimated on the training side only; per-fold re-estimation inside the OOF loop). Analytic cohort 4,302 rows → training 2,849 (814 positive) / test 1,226 (355 positive).

`results_china/` and `results_leakfix_1205/` contain model outputs and outcome labels only; no predictor values from the Kaggle source are included.

## 2. Main pipeline (run in order; working directory = repository root)

| # | Script | Manuscript section | Output |
| --- | --- | --- | --- |
| 1 | `1_Pima建模.py` | §3.2.1 / Table 1 (Pima) | `results_pima/` `figures_pima/` |
| 2 | `2_中国数据建模.py` | §3.2.2 / Table 2 / Table 5 (PUC) | `results_china/` `figures_china/` |
| 3 | `3_消融实验.py` | §3.2.5 / Table 4 / Figure 2 | `results_ablation/` |
| 4 | `4_跨数据集迁移.py` | §3.2.4 (needs 2) | `results_transfer/` |
| 5 | `5_数据可信度分析.py` | §3.6 / Table S1 | `results_credibility/` |
| 6 | `6_生成论文图表.py` | Figures 1–5 (needs 2, 3) | `figures_paper/` |
| 8, 10–12, 14, 16, 18, 19 | `8_…py`, `10_…py` ~ `19_…py` | supplementary checks (R2–R8, inference benchmark, paired differences, CIs) | `results_extra/` `results_benchmark/` etc. |
| **25** | **`25_OOF选模_全规则.py`** | **§2.4.1 OOF model selection, full lexicographic rule (recall≥0.92 → max F₂ → min missed → max specificity); 5-fold, everything redone inside each fold; threshold taken from pooled OOF predictions; never touches the test set** | `results_extra/OOF_select_1120/` + `logs/25_*.txt` |
| **26** | **`26_重跑_表1表2_全数值.py`** | **seed-42 rerun of Tables 1–2: all values + per-model confusion matrices + AUC 95% CI (2,000 bootstrap)** | `results_rerun_1120/` + `logs/26_*.txt` |
| **27** | **`27_导出投稿图表.py`** | **exports the submitted figures/tables (Figures 1–5 + S1; Tables 1–6, S1, S3, S4) from the archived outputs** | edit the `OUT` path at the top of the script before running |
| **28** | **`28_归档补存_LGB五折与BrierCI.py`** | **archival supplement (§3.6.1 LightGBM five-split comparator; PUC Voting Brier 95% CI) — recomputed from archived inputs only, reproduces the manuscript values exactly** | `results_extra/R3b_lgb_5split_stability.csv` `results_extra/R9_puc_brier_ci.csv` |
| **30** | **`30_无泄漏_OOF选模.py`** | **leak-free rerun of §2.4.1 OOF model selection (full lexicographic rule); preprocessing estimated per fold on training rows only** | `results_leakfix_1205/oof_*.csv` + `logs/30_*.txt` |
| **31** | **`31_无泄漏_主模型重跑.py`** | **leak-free rerun of Tables 1–2 seven-model evaluation (per-model OOF thresholds, AUC 95% CI, Brier)** | `results_leakfix_1205/table2_puc_full.csv` + `logs/31_*.txt` |
| **32** | **`32_无泄漏_补充分析.py`** | **leak-free rerun of sensitivity analyses (glucose-excluded, repeated values, five-split stability, transportability, ablation, DCA, risk stratification, SHAP)** | `results_leakfix_1205/` + `logs/32_*.txt` |
| **33** | **`33_无泄漏_汇总导出.py`** | **aggregates all leak-free rerun results (sample flow, seven models, sensitivities) into one summary** | `results_leakfix_1205/汇总_结果汇总.csv` + `logs/33_*.txt` |
| **34** | **`34_无泄漏_图表补齐.py`** | **generates the leak-free figures (Figures 1–5 + S1: ROC, ablation, threshold curve, DCA, SHAP, exclusion flow)** | `figures_leakfix_1205/` |
| **35** | **`35_改稿回填_统计复算.py`** | **statistical recomputation from archived predictions only (no model fitting): Brier 95% CIs, specified-threshold DCA net benefit, sample-flow cross-checks** | `results_leakfix_1205/复算统计量.csv` |

Shared helpers: `工具函数.py` (bootstrap CI, Brier, calibration, threshold sensitivity, benchmark) and `补充实验工具.py` (QC/feature engineering/model-grid helpers used by the supplementary scripts). Neither is run standalone. `无泄漏预处理.py` (leak-free preprocessing: fixed rules, training-side IQR/median estimation, fold-level refit) is likewise a module, called by scripts 30–35.

Environment: Python 3.7.3, scikit-learn 1.0.2, xgboost 1.6.2, lightgbm 4.6.0, numpy 1.21.6, pandas 1.3.5 (see logs for exact versions). Single fixed random seed 42 for splitting, CV, bootstrap and model randomness.

## 3. Reproducibility / audit artifacts (2026-11-20)

| Item | Location |
| ---- | ---- |
| Code ↔ manuscript discrepancy table (5 items + extras) | `核对报告_1120.md` |
| Old-vs-new results comparison | `新旧对比_1120.md` |
| OOF full-rule selection outputs + per-fold LASSO records | `results_extra/OOF_select_1120/` |
| Rerun Tables 1–2 with confusion matrices and AUC CIs | `results_rerun_1120/` |
| **Leak-free rerun (2026-12-05): all PUC outputs under training-side-only preprocessing** | **`results_leakfix_1205/`** |
| **Leak-free rerun figures (Figures 1–5 + S1) and run logs** | **`figures_leakfix_1205/`, `logs/30_*.txt`–`logs/33_*.txt`** |
| **Statistical recomputation from archived predictions (Brier CIs, DCA net benefit)** | **`results_leakfix_1205/复算统计量.csv`** |
| Run logs (timestamps, versions, seeds) | `logs/25_OOF选模_run_1120.txt`, `logs/26_重跑_run_1120.txt` |
| LGB five-split comparator (§3.6.1) + PUC Voting Brier 95% CI (archival supplement, script 28) | `results_extra/R3b_lgb_5split_stability.csv`, `results_extra/R9_puc_brier_ci.csv` |
| Pinned environment | `requirements.txt` |

Key audited points: the soft-voting ensemble has **five** members (LR/SVM/RF/XGBoost/LightGBM) in the code and in all reported numbers; model selection follows the out-of-fold lexicographic rule of §2.4.1 implemented in `25_OOF选模_全规则.py`; the seed-42 rerun reproduces the published test-set values exactly (see `新旧对比_1120.md`).

## 4. Legacy scripts

`pima-deal.py`, `chinese-deal.py`, `supplemental_analysis.py` belong to an earlier manuscript version (*Risk screening assessment of diabetes prevalence based on XGBoost and Voting*) and are kept for provenance; they are superseded by the numbered scripts above.

---

# 基于 XGBoost 与 Voting 的糖尿病患病风险筛查评估(旧稿存档)

本部分对应旧稿《基于XGBoost与Voting的糖尿病患病风险筛查评估》的 3 个脚本(`pima-deal.py`、`chinese_deal.py`、`supplemental_analysis.py`),已由上文编号脚本取代,保留备查。
