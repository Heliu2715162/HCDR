# Project Brief: Home Credit Default Risk

**Competition:** [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/overview) (Kaggle)
**Aim:** Predict how capable each applicant is of repaying a loan — output a probability of default (`TARGET = 1`) per `SK_ID_CURR`, evaluated by ROC-AUC.
**Data:** Applicant-level application data plus five auxiliary relational tables (credit bureau history, previous Home Credit applications, POS/cash balances, credit card balances, installment payments).
**Pipeline:** Two notebooks — `feature_eng.ipynb` (data prep + feature construction) and `model.ipynb` (training + prediction).

---

## 1. Data Preprocessing

| Method | Description |
|---|---|
| **Anomaly correction** | `DAYS_EMPLOYED` placeholder value (365243, a "not employed" flag) replaced with `NaN`; captured separately as a binary indicator (`DAYS_EMPLOYED_ANOM`). |
| **Categorical-to-binary mapping** | `FLAG_OWN_CAR`, `FLAG_OWN_REALTY` (Y/N) and `CODE_GENDER` (M/F/XNA) manually mapped to 0/1, with the ambiguous `XNA` gender mapped to `NaN` rather than forced into a category. |
| **Missing-value handling** | No imputation performed — missing values are left as `NaN` throughout, relying on LightGBM's native support for missing-value splits. |
| **Schema-defensive filtering** | Aggregation and merge steps check column existence before use (`if col in df.columns`), protecting against schema drift between train/test or raw file versions. |
| **Column-name sanitization** | Post one-hot encoding, feature names are stripped of special characters and de-duplicated (`sanitize_columns`) to satisfy LightGBM's naming requirements. |

## 2. Feature Engineering

**Method type: relational aggregation + domain-driven ratio construction.**

- **Multi-table aggregation:** Five custom functions (`agg_bureau`, `agg_previous_application`, `agg_pos_cash`, `agg_credit_card`, `agg_installments`) roll each one-to-many auxiliary table up to one row per applicant via `groupby("SK_ID_CURR").agg(...)`, using `count`, `sum`, `mean`, `min`, `max`, and `nunique`. Binary flags (e.g. `IS_LATE`, `CREDIT_IS_ACTIVE`, `WAS_APPROVED`) are derived first so their sums yield interpretable counts/rates.
- **Nested aggregation:** `bureau_balance` (monthly, per credit line) is rolled up to one row per credit line before being merged into `bureau` (per applicant) — a two-level roll-up.
- **Ratio/derived features:** Domain-informed ratios such as `CREDIT_TO_INCOME`, `ANNUITY_TO_INCOME`, `ANNUITY_TO_CREDIT`, `EMPLOYED_TO_AGE_RATIO`, and cross-column statistics over the three `EXT_SOURCE` scores (mean, std, min, max, missing-count).
- **Encoding:** One-hot encoding (`pd.get_dummies(..., dummy_na=True)`) applied to remaining categorical columns, explicitly preserving missingness as its own category.
- **Train/test alignment:** `train_feats.align(df_test, join="left", axis=1, fill_value=0)` guarantees identical column sets between train and test after independent one-hot encoding, preventing shape mismatches at inference.
- **Feature selection (base pipeline):** No explicit pre-selection filter is applied before the first training pass — LightGBM's built-in regularization and subsampling implicitly down-weight low-signal features. Post-hoc feature importance (averaged across CV folds) is used for diagnostic ranking in the base pipeline.

Final feature matrix: **~323 columns**, covering application-level, bureau, previous-application, POS/cash, credit card, and installment-derived features.

### Feature Selection Stage — Null Importance (Target Permutation)

**Method type: statistical significance filtering via label permutation**, applied as a refinement stage on top of the base feature set.

Standard LightGBM feature importance only shows *how much a feature was used*, which is biased toward high-cardinality/continuous columns and can't distinguish genuine signal from importance a feature would earn by chance alone. Null importance addresses this directly:

1. **Actual importance** — the fold-averaged importance already computed from training on the real `X`/`y`.
2. **Null distribution** — `y` is randomly shuffled (breaking any real feature–target relationship by construction) and the model is retrained on the same `X` against this scrambled target, repeated ~25 times with different shuffles. Each feature's importance in these runs reflects purely structural/incidental usefulness, since no genuine signal remains to be found.
3. **Scoring** — each feature's actual importance is compared against the **75th percentile** of its own null distribution (a stricter bar than the mean, since roughly half of all noise runs exceed the mean by definition):
   `score = log(1e-10 + actual_importance / (1 + null_p75))`
4. **Selection** — only features with `score > 0` (actual importance clearly exceeding the noise ceiling) are retained; features indistinguishable from noise are dropped.
5. **Retraining & validation** — the same 5-fold Stratified CV / early-stopped LightGBM setup is re-run on the reduced feature set, and its OOF AUC is compared against the full-feature-set OOF AUC to confirm pruning doesn't hurt (or improves) generalization before producing a second submission file.

This method — popularized in a widely cited Kaggle notebook for this exact competition — is data-driven rather than an arbitrary top-N cutoff: the number of retained features depends entirely on how many clear the statistical noise threshold, and it specifically targets the false positives (e.g. sparse one-hot dummy columns) that plain importance rankings tend to overrate.

## 3. Model Building

| Aspect | Method |
|---|---|
| **Algorithm** | LightGBM (`LGBMClassifier`), gradient-boosted decision trees, binary objective. |
| **Class imbalance handling** | `is_unbalance=True` to compensate for the ~8% default rate. |
| **Hyperparameters** | Moderate leaf count (`num_leaves=34`), low learning rate (0.02), feature/row subsampling (`feature_fraction=0.9`, `bagging_fraction=0.8`), L1/L2 regularization (`reg_alpha`, `reg_lambda=0.1`). |
| **Iteration control** | High capped `n_estimators` (5000) combined with early stopping (200 rounds) so the effective tree count is determined by validation performance rather than fixed in advance. |
| **Ensembling** | 5-model ensemble — one model per cross-validation fold, with test predictions averaged across all five. |

## 4. Evaluation

| Method | Purpose |
|---|---|
| **Stratified K-Fold Cross-Validation** (5 folds, shuffled, fixed seed) | Preserves the target's class ratio across folds given the imbalanced default rate. |
| **Out-of-fold (OOF) predictions** | Every training row is predicted exactly once by a model that never saw it in training, giving a leakage-free estimate of generalization performance. |
| **Metric: ROC-AUC** | Matches the competition's own scoring metric; computed per-fold and as a single pooled OOF score. |
| **Reported results** | Mean fold AUC ≈ 0.787 (± 0.003); Overall OOF AUC ≈ 0.787. |
| **Feature importance analysis** | Fold-averaged LightGBM importances used to interpret which engineered features (`ANNUITY_TO_CREDIT`, `EXT_SOURCE_3`, `EXT_SOURCE_MEAN`, bureau/installment aggregates) drove predictions. |
| **Submission validation** | Automated sanity checks before export — correct row count, valid probability range [0,1], unique IDs, no missing values. |

---

## Summary

This is a classic **tabular gradient-boosting pipeline** built around relational feature aggregation rather than deep learning: raw multi-table transactional history is compressed into a wide, applicant-level feature matrix through systematic `groupby`-based aggregation and domain ratio engineering, encoded via one-hot encoding with explicit missingness handling, refined through a statistically grounded null-importance feature selection stage, and modeled with a regularized, early-stopped LightGBM ensemble evaluated through stratified cross-validation and OOF AUC — directly aligned with the competition's evaluation metric.
