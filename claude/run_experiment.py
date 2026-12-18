"""
run_experiment.py
=================
Group-aware, leakage-safe benchmark of Random Forest and XGBoost on the
cleaned MLNN diabetes workbook: eight fits, a strict ``results_summary.json``,
and a Blues PNG visual suite in ``visuals/``.

Design (seed 733 everywhere; duplicates kept together by group id)
------------------------------------------------------------------
* NESTED cuts: the 69% train is a strict subset of the 84% train, so the
  "training overlap" is exactly the 69% train (test sets nest too).
* ONE SHARED curve pool = 20% of that overlap, held out of search, training,
  the test sets and the fold-error checks. It is used only for the loss curves.
* Working training set per cut = (cut train) minus the curve pool.
* Per-fold preprocessing, fit on the fold's train portion only: mask
  biological zeros + Age (>100 / <18) to NaN, add missingness indicators,
  median-impute, standardise.

The EIGHT fits = 2 cuts {84, 69} x 2 models {RandomForest, XGBoost}
x 2 versions {default, randomized_search}. The search = 25 unweighted trials,
5 grouped-stratified folds, one worker (n_jobs=1), refit on PR AUC.

results_summary.json (strict: sort_keys, allow_nan=False) records per fit:
  * test_scores        ordered list of TEN scalar test scores, with
                       average_precision and roc_auc AHEAD of the other eight
                       (accuracy, balanced_accuracy, precision, recall,
                        specificity, f1, log_loss, brier_score)
  * confusion          the four counts tn, fp, fn, tp on the test set
  * settings           resolved get_params; for XGBoost also booster_config
                       from Booster.save_config()
  * importances        named feature importances
  * age_error_table    out-of-fold error rate per age band, null for empty
                       bands (and a 'blank' band for masked/odd ages)
  * cv_pr_auc/roc_auc  the five grouped-stratified fold scores

visuals/ (300 dpi, Blues):
  four EDA charts, eight separate confusion figures (Actual/Predicted),
  per-cut loss curves (ticks at 1 and every multiple of ten up to 50),
  per-(cut,model) importance plots and age-error charts.

Run:  python run_experiment.py
"""
from __future__ import annotations
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import randint, uniform, gaussian_kde
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                     RandomizedSearchCV, cross_validate,
                                     cross_val_predict)
from sklearn.metrics import (average_precision_score, roc_auc_score, log_loss,
                             confusion_matrix, accuracy_score,
                             balanced_accuracy_score, precision_score,
                             recall_score, f1_score, brier_score_loss)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from clean_data import (SCRIPTS, VISUALS_DIR, SEED, FEATURES, BIO_ZERO,
                        BioAgeMask, build_preprocessor, feature_names_after,
                        excel_row_to_pos, find_workbook, load_clean,
                        make_groups, rel, AGE_MIN, AGE_MAX)

N_TRIALS = 25
N_FOLDS = 5
MAX_TREES = 50
AGE_BINS = [18, 30, 40, 50, 60, 200]
AGE_LABELS = ["18-29", "30-39", "40-49", "50-59", "60+"]
SCORERS = {"pr_auc": "average_precision", "roc_auc": "roc_auc"}
# Ten scalar TEST scores, in the required order: AP and ROC first.
TEST_SCORE_ORDER = ["average_precision", "roc_auc", "accuracy",
                    "balanced_accuracy", "precision", "recall", "specificity",
                    "f1", "log_loss", "brier_score"]
MODELS = ("RandomForest", "XGBoost")
CUTS = ("84", "69")
VERSIONS = ("default", "randomized_search")
OUT_JSON = SCRIPTS / "results_summary.json"     # beside the scripts

BLUES = plt.get_cmap("Blues")
CHARCOAL = "#36454F"
plt.rcParams.update({"figure.dpi": 300, "savefig.dpi": 300,
                     "font.size": 10, "axes.titlesize": 11})


# --------------------------------------------------------------------------
# estimators + pipeline
# --------------------------------------------------------------------------
def make_estimator(kind: str):
    if kind == "RandomForest":
        return RandomForestClassifier(random_state=SEED, n_jobs=1,
                                      class_weight=None)
    if kind == "XGBoost":
        return XGBClassifier(random_state=SEED, n_jobs=1,
                             eval_metric="logloss", importance_type="gain")
    raise ValueError(kind)


def make_pipeline(kind: str) -> Pipeline:
    return Pipeline([
        ("mask", BioAgeMask(tuple(FEATURES))),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("clf", make_estimator(kind)),
    ])


def search_space(kind: str) -> dict:
    if kind == "RandomForest":
        return {
            "clf__n_estimators": randint(100, 400),
            "clf__max_depth": [None, 4, 6, 8, 12],
            "clf__min_samples_leaf": randint(1, 8),
            "clf__max_features": ["sqrt", "log2", None],
        }
    return {
        "clf__n_estimators": randint(100, 400),
        "clf__max_depth": randint(2, 8),
        "clf__learning_rate": uniform(0.01, 0.30),
        "clf__subsample": uniform(0.6, 0.4),
        "clf__colsample_bytree": uniform(0.6, 0.4),
        "clf__min_child_weight": randint(1, 8),
    }


def pipe_feature_names(pipe: Pipeline) -> list[str]:
    imp = pipe.named_steps["impute"]
    return list(FEATURES) + [f"{FEATURES[i]}_missing"
                             for i in imp.indicator_.features_]


# --------------------------------------------------------------------------
# splits — nested grouped cuts + shared 20% curve pool
# --------------------------------------------------------------------------
def _gss(idx, groups, y, test_size):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=SEED)
    tr, te = next(gss.split(idx, y[idx], groups[idx]))
    return idx[tr], idx[te]


def build_splits(y, groups):
    allidx = np.arange(len(y))
    train84, test84 = _gss(allidx, groups, y, 0.16)
    inner = (0.84 - 0.69) / 0.84                       # keep 69/84 of train84
    train69, band15 = _gss(train84, groups, y, inner)
    test69 = np.sort(np.concatenate([test84, band15]))
    overlap = train69                                   # nested => overlap == 69 train
    work69, curve = _gss(overlap, groups, y, 0.20)      # shared curve pool
    work84 = np.sort(np.setdiff1d(train84, curve))
    return {
        "train84": train84, "test84": test84,
        "train69": train69, "test69": test69,
        "overlap": overlap, "curve": np.sort(curve),
        "work84": work84, "work69": np.sort(work69),
    }


def fold_of(pos: int, work_idx, groups, y):
    """1-based CV fold whose validation part contains df row `pos`, else None."""
    if pos not in set(work_idx.tolist()):
        return None
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(sgkf.split(work_idx, y[work_idx], groups[work_idx]), 1):
        if pos in set(work_idx[va].tolist()):
            return k
    return None


def placement(excel_row: int, S, groups, y, ages):
    """Track an Excel row (1-based, counting the blank row + header)."""
    pos = excel_row_to_pos(excel_row)
    age = float(ages[pos])
    out = {"excel_row": int(excel_row), "df_row": int(pos), "age": age,
           "age_blank_after_mask": bool(np.isnan(age) or age < AGE_MIN or age > AGE_MAX)}
    for cut in CUTS:
        if pos in set(S[f"test{cut}"].tolist()):
            where = "test"
        elif pos in set(S["curve"].tolist()):
            where = "curve_pool"
        else:
            where = "working_train"
        out[f"cut{cut}"] = {"where": where,
                            "cv_fold": fold_of(pos, S[f"work{cut}"], groups, y)}
    return out


# --------------------------------------------------------------------------
# scoring helpers
# --------------------------------------------------------------------------
def scalar_test_scores(yte, proba, pred) -> list[dict]:
    """Ten scalar test scores in TEST_SCORE_ORDER (AP and ROC first)."""
    tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) else None
    vals = {
        "average_precision": float(average_precision_score(yte, proba)),
        "roc_auc": float(roc_auc_score(yte, proba)),
        "accuracy": float(accuracy_score(yte, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
        "precision": float(precision_score(yte, pred, zero_division=0)),
        "recall": float(recall_score(yte, pred, zero_division=0)),
        "specificity": (float(spec) if spec is not None else None),
        "f1": float(f1_score(yte, pred, zero_division=0)),
        "log_loss": float(log_loss(yte, proba, labels=[0, 1])),
        "brier_score": float(brier_score_loss(yte, proba)),
    }
    return [{"name": n, "value": vals[n]} for n in TEST_SCORE_ORDER]


def confusion_counts(yte, pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def importances_block(pipe) -> dict:
    names = pipe_feature_names(pipe)
    vals = pipe.named_steps["clf"].feature_importances_
    return {n: float(v) for n, v in zip(names, vals)}


def settings_block(kind, pipe) -> dict:
    clf = pipe.named_steps["clf"]
    out = {"get_params": {k: _jsonable(v) for k, v in clf.get_params().items()}}
    if kind == "XGBoost":
        out["booster_config"] = json.loads(clf.get_booster().save_config())
    return out


def age_error_table(estimator, Xwork, ywork, ages_work, groups_work) -> dict:
    """OOF misclassification rate per age band; empty bands -> null error_rate.

    A 'blank' band collects records whose Age is blank/odd (NaN or outside
    18..100). Every band, the 'blank' band included, gets a MEASURED error_rate
    whenever it has records; error_rate is null only when the band is empty.
    """
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = cross_val_predict(estimator, Xwork, ywork, cv=sgkf,
                            groups=groups_work, n_jobs=1)
    wrong = (oof != ywork).astype(float)
    valid = ~np.isnan(ages_work) & (ages_work >= AGE_MIN) & (ages_work <= AGE_MAX)
    band = np.full(len(ages_work), -1, dtype=int)
    band[valid] = np.digitize(ages_work[valid], AGE_BINS[1:-1])    # 0..4
    table = {}
    for b, label in enumerate(AGE_LABELS):
        m = valid & (band == b)
        table[label] = {"n": int(m.sum()),
                        "error_rate": (float(wrong[m].mean()) if m.any() else None)}
    # masked/odd ages: a measured rate whenever the band has records; null only if empty
    blank = ~valid
    table["blank"] = {"n": int(blank.sum()),
                      "error_rate": (float(wrong[blank].mean()) if blank.any() else None)}
    return table


# --------------------------------------------------------------------------
# per (cut, model) evaluation  -> (serialisable block, fitted pipelines)
# --------------------------------------------------------------------------
def evaluate(kind, Xwork, ywork, groups_work, ages_work, Xte, yte):
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    block, fits = {}, {}

    # ---- default ----
    cv = cross_validate(make_pipeline(kind), Xwork, ywork, cv=sgkf,
                        groups=groups_work, scoring=SCORERS, n_jobs=1)
    dft = make_pipeline(kind).fit(Xwork, ywork)
    proba = dft.predict_proba(Xte)[:, 1]
    pred = dft.predict(Xte)
    block["default"] = {
        "test_scores": scalar_test_scores(yte, proba, pred),
        "confusion": confusion_counts(yte, pred),
        "settings": settings_block(kind, dft),
        "importances": importances_block(dft),
        "age_error_table": age_error_table(make_pipeline(kind), Xwork, ywork,
                                           ages_work, groups_work),
        "cv_pr_auc": [float(v) for v in cv["test_pr_auc"]],
        "cv_roc_auc": [float(v) for v in cv["test_roc_auc"]],
    }
    fits["default"] = dft

    # ---- randomized search ----
    search = RandomizedSearchCV(
        make_pipeline(kind), search_space(kind), n_iter=N_TRIALS, cv=sgkf,
        scoring=SCORERS, refit="pr_auc", n_jobs=1, random_state=SEED)
    search.fit(Xwork, ywork, groups=groups_work)
    bi = search.best_index_
    best = search.best_estimator_
    proba = best.predict_proba(Xte)[:, 1]
    pred = best.predict(Xte)
    block["randomized_search"] = {
        "best_params": {k: _jsonable(v) for k, v in search.best_params_.items()},
        "test_scores": scalar_test_scores(yte, proba, pred),
        "confusion": confusion_counts(yte, pred),
        "settings": settings_block(kind, best),
        "importances": importances_block(best),
        "age_error_table": age_error_table(
            make_pipeline(kind).set_params(**search.best_params_),
            Xwork, ywork, ages_work, groups_work),
        "cv_pr_auc": [float(search.cv_results_[f"split{k}_test_pr_auc"][bi])
                      for k in range(N_FOLDS)],
        "cv_roc_auc": [float(search.cv_results_[f"split{k}_test_roc_auc"][bi])
                       for k in range(N_FOLDS)],
    }
    fits["randomized_search"] = best
    return block, fits


def loss_curves(Xwork, ywork, Xcurve, ycurve):
    """Log loss on the shared curve pool as trees go 1..MAX_TREES."""
    pre = build_preprocessor().fit(Xwork, ywork)
    Xtr, Xcv = pre.transform(Xwork), pre.transform(Xcurve)
    xs = list(range(1, MAX_TREES + 1))
    curves = {}
    rf = RandomForestClassifier(n_estimators=1, warm_start=True,
                                random_state=SEED, n_jobs=1)
    rf_ll = []
    for n in xs:
        rf.n_estimators = n
        rf.fit(Xtr, ywork)
        rf_ll.append(log_loss(ycurve, rf.predict_proba(Xcv)[:, 1], labels=[0, 1]))
    curves["RandomForest"] = rf_ll
    xgb = XGBClassifier(n_estimators=MAX_TREES, random_state=SEED, n_jobs=1,
                        eval_metric="logloss").fit(Xtr, ywork)
    xgb_ll = [log_loss(ycurve, xgb.predict_proba(Xcv, iteration_range=(0, n))[:, 1],
                       labels=[0, 1]) for n in xs]
    curves["XGBoost"] = xgb_ll
    return xs, curves


# --------------------------------------------------------------------------
# JSON sanitising (strict: no NaN/Infinity; numpy -> python)
# --------------------------------------------------------------------------
def _jsonable(v):
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, np.bool_):
        return bool(v)
    if v is None or isinstance(v, (bool, int, str, float)):
        return v
    return str(v)


def sanitise(obj):
    if isinstance(obj, dict):
        return {str(k): sanitise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitise(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return _jsonable(obj)
    return obj


# --------------------------------------------------------------------------
# figures  (300 dpi, Blues, generous margins)
# --------------------------------------------------------------------------
def _save(fig, name):
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)
    path = VISUALS_DIR / name
    fig.savefig(path, bbox_inches="tight", pad_inches=0.3, facecolor="white")
    plt.close(fig)
    print(f"  wrote {rel(path)}")


def _masked_df(df):
    m = df.copy()
    for c in BIO_ZERO:
        m.loc[m[c] == 0, c] = np.nan
    m.loc[(m["Age"] > AGE_MAX) | (m["Age"] < AGE_MIN), "Age"] = np.nan
    return m


def fig_eda(df):
    m = _masked_df(df)

    # (1) class balance in Observations (counts), with the 65.1% majority reference
    vc = df["Outcome"].value_counts().reindex([0, 1]).fillna(0)
    total = float(vc.sum())
    maj_share = float(vc[0] / total)                     # negative = majority class
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.bar(["Negative", "Positive"], vc.values,
           color=[BLUES(0.45), BLUES(0.8)], edgecolor=CHARCOAL)
    ax.axhline(maj_share * total, ls="--", color=CHARCOAL, lw=1.3,
               label=f"majority / no-information rate = {maj_share:.1%}")
    for i, v in enumerate(vc.values):
        ax.text(i, v + total * 0.012, f"{int(v)}\n({v / total:.1%})",
                ha="center", color=CHARCOAL)
    ax.set_ylim(0, total * 1.08); ax.set_ylabel("Observations")
    ax.set_title("Class balance (Outcome)"); ax.legend(loc="upper right")
    _save(fig, "eda_01_class_observations.png")

    # (2) densities by outcome with charcoal median marks
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, feat in zip(axes.ravel(), FEATURES):
        for cls, shade in [(0, 0.45), (1, 0.8)]:
            vals = m.loc[m["Outcome"] == cls, feat].dropna().values
            if len(vals) > 1:
                xs = np.linspace(vals.min(), vals.max(), 200)
                ax.fill_between(xs, gaussian_kde(vals)(xs), alpha=0.55,
                                color=BLUES(shade), label=f"Outcome {cls}")
        ax.axvline(m[feat].median(), color=CHARCOAL, ls="--", lw=1.3)
        ax.set_title(feat); ax.set_yticks([])
    axes.ravel()[0].legend(fontsize=8)
    fig.suptitle("Feature densities by outcome (charcoal dashed = median)", y=1.0)
    fig.tight_layout()
    _save(fig, "eda_02_densities_by_outcome.png")

    # (3) Kendall correlation, showing the LOWER triangle (upper cells masked)
    kt = m[FEATURES].corr(method="kendall")
    upper = np.triu(np.ones_like(kt, dtype=bool), k=1)      # mask strict upper
    disp = np.ma.array(kt.values, mask=upper)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(disp, cmap=BLUES, vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES))); ax.set_yticks(range(len(FEATURES)))
    ax.set_xticklabels(FEATURES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(FEATURES, fontsize=8)
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            if not upper[i, j]:
                ax.text(j, i, f"{kt.values[i, j]:.2f}", ha="center", va="center",
                        fontsize=7,
                        color="white" if abs(kt.values[i, j]) > 0.5 else CHARCOAL)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Kendall tau")
    ax.set_title("Kendall correlation (lower triangle)")
    _save(fig, "eda_03_kendall_lower_triangle.png")

    # (4) single grouped chart: positive rate by BMI band and by pregnancy band
    overall = float(df["Outcome"].mean())
    bcat = pd.cut(m["BMI"], [0, 18.5, 25, 30, 100],
                  labels=["<18.5", "18.5-25", "25-30", "30+"])
    pcat = pd.cut(df["Pregnancies"], [-0.1, 0, 2, 5, 20],
                  labels=["0", "1-2", "3-5", "6+"])
    pr_bmi = df["Outcome"].astype(float).groupby(bcat, observed=False).mean()
    pr_preg = df["Outcome"].astype(float).groupby(pcat, observed=False).mean()
    blabels, plabels = list(pr_bmi.index.astype(str)), list(pr_preg.index.astype(str))
    xb = np.arange(len(blabels))
    xp = np.arange(len(plabels)) + len(blabels) + 1          # gap between groups
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.bar(xb, pr_bmi.values, color=BLUES(0.55), edgecolor=CHARCOAL, label="BMI band")
    ax.bar(xp, pr_preg.values, color=BLUES(0.85), edgecolor=CHARCOAL, label="Pregnancy band")
    ax.axhline(overall, ls="--", color=CHARCOAL, lw=1.2,
               label=f"overall positive rate = {overall:.1%}")
    for x, v in list(zip(xb, pr_bmi.values)) + list(zip(xp, pr_preg.values)):
        if np.isfinite(v):
            ax.text(x, v + 0.012, f"{v:.0%}", ha="center", fontsize=8, color=CHARCOAL)
    ax.set_xticks(list(xb) + list(xp)); ax.set_xticklabels(blabels + plabels)
    ax.set_ylim(0, max(0.8, np.nanmax(list(pr_bmi.values) + list(pr_preg.values)) * 1.25))
    ax.margins(x=0.03)
    gap = len(blabels)
    ax.text((len(blabels) - 1) / 2, -0.12, "BMI", ha="center", transform=ax.get_xaxis_transform(),
            fontsize=10, color=CHARCOAL)
    ax.text(gap + 1 + (len(plabels) - 1) / 2, -0.12, "Pregnancies", ha="center",
            transform=ax.get_xaxis_transform(), fontsize=10, color=CHARCOAL)
    ax.set_ylabel("Positive rate"); ax.set_title("Positive rate by BMI and pregnancy bands")
    ax.legend(loc="upper left"); fig.tight_layout()
    _save(fig, "eda_04_positive_rate_bmi_pregnancy.png")


def fig_confusion(cut, kind, version, conf):
    cm = np.array([[conf["tn"], conf["fp"]], [conf["fn"], conf["tp"]]])
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.imshow(cm, cmap=BLUES)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Neg", "Pos"]); ax.set_yticklabels(["Neg", "Pos"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    vmax = cm.max() or 1
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > vmax * 0.5 else CHARCOAL)
    ax.set_title(f"{kind} {version}\ncut {cut}% (test)")
    _save(fig, f"confusion_cut{cut}_{kind}_{version}.png")


def fig_loss_curve(cut, xs, curves):
    fig, ax = plt.subplots(figsize=(8, 5))
    for kind, shade in [("RandomForest", 0.8), ("XGBoost", 0.45)]:
        ax.plot(xs, curves[kind], marker="o", ms=3, lw=2,
                color=BLUES(shade), label=kind)
    ticks = [1] + list(range(10, MAX_TREES + 1, 10))
    ax.set_xticks(ticks); ax.set_xlim(1 - 2, MAX_TREES + 2)      # room around ticks
    ax.margins(y=0.08)
    ax.set_xlabel("Number of trees"); ax.set_ylabel("Log loss (shared curve pool)")
    ax.set_title(f"Loss curves — cut {cut}%"); ax.legend(); ax.grid(alpha=0.3, color=CHARCOAL)
    _save(fig, f"loss_curve_cut{cut}.png")


def fig_importance(cut, kind, imp_default, imp_tuned):
    names = list(imp_default.keys())
    order = np.argsort([imp_tuned.get(n, 0) for n in names])
    names = [names[i] for i in order]
    yv = np.arange(len(names)); h = 0.4
    fig, ax = plt.subplots(figsize=(8, max(4, 0.42 * len(names))))
    ax.barh(yv - h/2, [imp_default[n] for n in names], h, label="default",
            color=BLUES(0.5), edgecolor=CHARCOAL)
    ax.barh(yv + h/2, [imp_tuned.get(n, 0) for n in names], h, label="tuned",
            color=BLUES(0.85), edgecolor=CHARCOAL)
    ax.set_yticks(yv); ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Importance"); ax.set_title(f"{kind} importances — cut {cut}%")
    ax.legend(); fig.tight_layout()
    _save(fig, f"importance_cut{cut}_{kind}.png")


def fig_age_error(cut, kind, tbl_default, tbl_tuned, baseline):
    bands = AGE_LABELS + ["blank"]
    xv = np.arange(len(bands)); w = 0.38

    def rates(tbl):
        return [tbl[b]["error_rate"] if tbl[b]["error_rate"] is not None else np.nan
                for b in bands]
    rd, rt = rates(tbl_default), rates(tbl_tuned)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(xv - w/2, rd, w, label="default", color=BLUES(0.5), edgecolor=CHARCOAL)
    ax.bar(xv + w/2, rt, w, label="tuned", color=BLUES(0.85), edgecolor=CHARCOAL)
    ax.axhline(baseline, ls="--", color=CHARCOAL, lw=1.2,
               label=f"positive-class baseline = {baseline:.3f}")
    for i, b in enumerate(bands):                      # mark empty/blank bands
        if tbl_default[b]["error_rate"] is None and tbl_tuned[b]["error_rate"] is None:
            ax.text(i, 0.01, "null", ha="center", va="bottom",
                    fontsize=8, color=CHARCOAL, rotation=90)
    ax.set_xticks(xv); ax.set_xticklabels(bands)
    ax.set_ylim(0, max(0.6, np.nanmax(rd + rt + [baseline]) * 1.3))
    ax.margins(x=0.04)
    ax.set_xlabel("Age band"); ax.set_ylabel("OOF misclassification rate")
    ax.set_title(f"{kind} age-band error — cut {cut}%"); ax.legend()
    fig.tight_layout()
    _save(fig, f"age_error_cut{cut}_{kind}.png")


# --------------------------------------------------------------------------
def main():
    book = find_workbook()
    print(f"Reading   {rel(book)}")
    df, raw_sig = load_clean(book)
    groups = make_groups(raw_sig)
    y = df["Outcome"].astype(int).to_numpy()
    X = df[FEATURES].to_numpy(dtype=float)
    ages = df["Age"].to_numpy(dtype=float)

    S = build_splits(y, groups)
    n = len(df)
    assert set(S["train69"]).issubset(set(S["train84"]))
    for a in ("test84", "test69", "work84", "work69"):
        assert len(set(S["curve"]) & set(S[a])) == 0
    sizes = {k: {"n": int(len(S[k])), "frac": round(len(S[k]) / n, 4)} for k in S}
    print("Split sizes:", {k: sizes[k]["n"] for k in
                           ["train84", "test84", "train69", "test69",
                            "overlap", "curve", "work84", "work69"]})

    summary = {
        "dataset": {
            "workbook": rel(book), "n_records": n,
            "n_duplicate_groups": int(np.sum(np.bincount(groups) > 1)),
            "features": FEATURES, "biological_zero_columns": BIO_ZERO,
            "class_balance": {str(k): float(v) for k, v in
                              df["Outcome"].value_counts(normalize=True).items()},
        },
        "design": {
            "seed": SEED, "cuts": list(CUTS), "nested_cuts": True,
            "curve_pool_pct_of_overlap": 20, "cv_folds": N_FOLDS,
            "search_trials": N_TRIALS, "search_workers": 1, "weighted": False,
            "test_score_order": TEST_SCORE_ORDER, "split_sizes": sizes,
        },
        "row_placements": {str(r): placement(r, S, groups, y, ages)
                           for r in (15, 91)},
        "results": {},
    }

    fitted = {}
    for cut, wk, tk in [("84", "work84", "test84"), ("69", "work69", "test69")]:
        work, test = S[wk], S[tk]
        Xw, yw, gw, aw = X[work], y[work], groups[work], ages[work]
        Xt, yt = X[test], y[test]
        summary["results"][cut] = {}
        fitted[cut] = {}
        for kind in MODELS:
            print(f"  cut {cut}%  {kind} ...", flush=True)
            block, fits = evaluate(kind, Xw, yw, gw, aw, Xt, yt)
            summary["results"][cut][kind] = block
            fitted[cut][kind] = fits

    OUT_JSON.write_text(
        json.dumps(sanitise(summary), indent=2, sort_keys=True,
                   ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote     {rel(OUT_JSON)}")

    # ---- figures ----
    print("Figures:")
    fig_eda(df)
    for cut in CUTS:
        for kind in MODELS:
            for ver in VERSIONS:
                fig_confusion(cut, kind, ver,
                              summary["results"][cut][kind][ver]["confusion"])
    for cut, wk in [("84", "work84"), ("69", "work69")]:
        xs, curves = loss_curves(X[S[wk]], y[S[wk]], X[S["curve"]], y[S["curve"]])
        fig_loss_curve(cut, xs, curves)
    for cut, wk in [("84", "work84"), ("69", "work69")]:
        baseline = float(y[S[wk]].mean())
        for kind in MODELS:
            res = summary["results"][cut][kind]
            fig_importance(cut, kind, res["default"]["importances"],
                           res["randomized_search"]["importances"])
            fig_age_error(cut, kind, res["default"]["age_error_table"],
                          res["randomized_search"]["age_error_table"], baseline)

    print("Row 15 placement:", summary["row_placements"]["15"])
    print("Row 91 placement:", summary["row_placements"]["91"])


if __name__ == "__main__":
    main()
