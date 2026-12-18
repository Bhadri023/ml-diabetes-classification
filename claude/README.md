# MLNN diabetes: grouped nested-cut benchmark (RF vs XGBoost)

Group-aware, leakage-safe comparison of Random Forest and XGBoost on the
deliberately "dirtied" Pima diabetes workbook, producing a strict JSON result
file and a Blues PNG visual suite.

## Layout

The workbook stays in the **`data` folder next to the script folder**; the
**`visuals/` folder and `results_summary.json` are written beside the scripts**:

```
<project>/
├── scripts/
│   ├── clean_data.py
│   ├── run_experiment.py
│   ├── README.md
│   ├── requirements.txt
│   ├── visuals/                 # 22 PNGs, beside the scripts
│   └── results_summary.json     # strict JSON, beside the scripts
└── data/
    └── MLNN_assignment_data_2026A.xlsx   # the named workbook (lookup unchanged)
```

Both scripts print paths **relative to `<project>`** (the parent of `scripts/`),
so logs read `data/…xlsx`, `scripts/results_summary.json`, `scripts/visuals/…png`.

## Run

```bash
cd scripts
pip install -r requirements.txt
python clean_data.py        # optional: sanity-check the cleaning
python run_experiment.py    # writes ./results_summary.json and ./visuals/*.png
```

## Cleaning (`clean_data.py`)

Sheet row 1 is blank and the header is on sheet row 2 (`header=1`), so sheet
row 3 is the first record (df row 0), giving 776 records. There are **no blank
cells**: every missing value is a written token (`?`, `N/A`, `null`, `None`,
`missing`, `zero`, and the sentinel `-999`, some with stray spaces). Numbers also
hide behind unit suffixes (`115 mg/dL`, `74 mmHg`, `34.2 kg/m2`), European decimal
commas (`24,2` → 24.2, **not** 242) and literal quotes (`"0.627"`). The target's
ten spellings collapse to `{1, 0}`.

Biological zeros and out-of-range Age are **not** masked at load time: they are
masked inside each fold so imputation/scaling never see validation data.

## Design (`run_experiment.py`)

- **Seed 733** everywhere; **duplicates stay together** (identical raw rows share
  a group id and every split/fold is group-aware, so the 8 duplicate groups never
  straddle a boundary).
- **Nested cuts**: the 69% train is a strict subset of the 84% train, so the
  "training overlap" is exactly the 69% train; test sets nest too.
- **One shared curve pool** = 20% of that overlap, held out of search, training,
  the test sets and the fold-error checks, and used **only** for the loss curves.
- **Per-fold preprocessing** (fit on the fold's train portion only): mask
  biological zeros (Glucose, BloodPressure, SkinThickness, Insulin, BMI) and Age
  `>100`/`<18` → NaN, add missingness indicators, median-impute, standardise.
- **Eight fits** = 2 cuts `{84, 69}` × 2 models `{RandomForest, XGBoost}` ×
  2 versions `{default, randomized_search}`. The search = **25 unweighted trials,
  5 grouped-stratified folds, one worker** (`n_jobs=1`), refit on PR AUC.

## `results_summary.json` (strict)

`sort_keys`, `allow_nan=False`: no `NaN`/`Infinity`; empty values are `null`.
Per fit (`results[cut][model][version]`):

- **`test_scores`**: an **ordered list** of the ten scalar test scores, with
  `average_precision` and `roc_auc` **ahead of** the other eight (`accuracy`,
  `balanced_accuracy`, `precision`, `recall`, `specificity`, `f1`, `log_loss`,
  `brier_score`). It is a JSON **list**, so the intended order survives
  `sort_keys` (which only reorders object keys, never list items); the canonical
  order is also in `design.test_score_order`.
- **`confusion`**: the four counts `tn, fp, fn, tp` on the cut's test set.
- **`settings`**: resolved `get_params`; for **XGBoost**, `settings.booster_config`
  additionally holds the booster defaults from `Booster.save_config()`.
  `randomized_search` also records `best_params`.
- **`importances`**: named importances (base features + `<feature>_missing`).
- **`age_error_table`**: out-of-fold error rate per age band with `n`. **A band
  carries a measured `error_rate` whenever it has records** (this includes the
  `blank` band of masked/odd ages, e.g. Excel rows 15 and 91); a band's
  `error_rate` is `null` **only when it is empty**.
- **`cv_pr_auc` / `cv_roc_auc`**: the five grouped-stratified fold scores.

## `visuals/` (300 dpi, Blues)

- **`eda_01_class_observations`**: class counts on an **Observations** axis, with
  the **65.1% majority / no-information reference** line visible across the plot.
- **`eda_02_densities_by_outcome`**: per-feature densities by outcome, charcoal medians.
- **`eda_03_kendall_lower_triangle`**: Kendall correlation showing the **lower triangle**.
- **`eda_04_positive_rate_bmi_pregnancy`**: a **single grouped chart** of positive
  rates by BMI band and by pregnancy band, with the overall positive-rate line.
- **eight separate confusion figures**: one per fit (test set), axes labelled
  **Actual** / **Predicted**.
- **loss curves** (`loss_curve_cut84/69`): RF vs XGB log loss on the shared curve
  pool, x-ticks at **1 and every multiple of ten up to 50**.
- **importance plots** and **age-error charts**: per (cut, model), default vs tuned,
  the age charts carrying the positive-class baseline.

Every figure uses `bbox_inches="tight", pad_inches=0.3` for room around labels,
legends and the baselines.

## The two odd ages: Excel rows 15 and 91

Rows are tracked by their **actual Excel sheet row** (1-based, counting the blank
row 1 and the header row 2; so Excel row _r_ = df row _r − 3_). Both are the
out-of-range ages the Age mask targets, and both fall in the `blank` age band
(which now still gets a measured error rate because it has records):

| Excel row | df row | Age | 84% cut | 69% cut |
|-----------|--------|-----|---------|---------|
| 15 | 12 | **500** | working-train, CV fold **1** | **test** |
| 91 | 88 | **−25** | working-train, CV fold **4** | working-train, CV fold **4** |

These are deterministic (seed 733 + group-aware splitter) and are reprinted on
every run and stored under `results_summary.json → row_placements`.
