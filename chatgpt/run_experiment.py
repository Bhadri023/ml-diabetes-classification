"""Run grouped Random Forest/XGBoost searches and export strict JSON/visuals."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from clean_data import FEATURES, ZERO_IS_MISSING, load_clean_data

SEED = 733
N_DRAWS = 25
N_FOLDS = 5
CURVE_TREES = [1, 10, 20, 30, 40, 50]
ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "results_summary.json"
VISUALS = ROOT / "visuals"
VISUALS.mkdir(exist_ok=True)
BLUE = "#2171b5"
LIGHT_BLUE = "#9ecae1"
CHARCOAL = "#222222"
sns.set_theme(style="whitegrid", palette="Blues")
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "font.size": 9})

RF_DISTRIBUTIONS = {
    "n_estimators": [50, 100, 150, 200],
    "max_depth": [None, 4, 6, 8, 12],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", 0.7, 1.0],
    "max_samples": [None, 0.7, 0.85, 1.0],
}
XGB_DISTRIBUTIONS = {
    "n_estimators": [50, 100, 150, 200],
    "max_depth": [2, 3, 4, 5],
    "learning_rate": [0.03, 0.05, 0.10, 0.20],
    "min_child_weight": [1, 3, 5],
    "subsample": [0.70, 0.85, 1.00],
    "colsample_bytree": [0.70, 0.85, 1.00],
    "reg_lambda": [0.5, 1.0, 3.0, 5.0],
}


class MaskAndFlags(BaseEstimator, TransformerMixin):
    """Mask values and create indicators when each fold/fit transforms data."""

    def fit(self, X: Any, y: Any = None) -> "MaskAndFlags":
        self.feature_names_in_ = np.asarray(
            list(X.columns) if hasattr(X, "columns") else FEATURES,
            dtype=object,
        )
        return self

    def transform(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
        else:
            frame = pd.DataFrame(X, columns=self.feature_names_in_)
        frame = frame.loc[:, list(self.feature_names_in_)].astype(float)
        frame.loc[(frame["Age"] < 18) | (frame["Age"] > 100), "Age"] = np.nan
        for column in ZERO_IS_MISSING:
            frame.loc[frame[column] == 0, column] = np.nan
        flags = frame.isna().astype(float)
        flags.columns = [f"{column} [was missing]" for column in frame.columns]
        return pd.concat([frame, flags], axis=1).to_numpy(dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        names = list(input_features) if input_features is not None else list(self.feature_names_in_)
        return np.asarray(names + [f"{column} [was missing]" for column in names], dtype=object)


def feature_names() -> list[str]:
    return FEATURES + [f"{column} [was missing]" for column in FEATURES]


def baseline_params(model_name: str) -> dict[str, Any]:
    if model_name == "Random Forest":
        return {"n_estimators": 100, "n_jobs": 1, "random_state": SEED, "class_weight": None}
    if model_name == "XGBoost":
        return {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "n_jobs": 1,
            "tree_method": "hist",
            "random_state": SEED,
            "scale_pos_weight": 1.0,
        }
    raise ValueError(f"Unknown model: {model_name}")


def distributions(model_name: str) -> dict[str, list[Any]]:
    if model_name == "Random Forest":
        return RF_DISTRIBUTIONS
    if model_name == "XGBoost":
        return XGB_DISTRIBUTIONS
    raise ValueError(f"Unknown model: {model_name}")


def make_pipeline(model_name: str, params: dict[str, Any] | None = None) -> Pipeline:
    settings = baseline_params(model_name) if params is None else dict(params)
    if model_name == "Random Forest":
        model = RandomForestClassifier(**settings)
    elif model_name == "XGBoost":
        model = XGBClassifier(**settings)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return Pipeline([
        ("mask_and_flags", MaskAndFlags()),
        ("median", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", model),
    ])


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None or isinstance(value, (str, int)):
        return value
    return str(value)


def save_figure(fig: plt.Figure, filename: str) -> None:
    fig.savefig(VISUALS / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def ten_scores(y_true: np.ndarray, probability: np.ndarray) -> tuple[dict[str, Any], dict[str, int]]:
    predicted = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if tn + fp else None
    scores = {
        "pr_auc": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)) if len(np.unique(y_true)) == 2 else None,
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "specificity": specificity,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "log_loss": float(log_loss(y_true, np.column_stack([1 - probability, probability]), labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, probability)),
    }
    counts = {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }
    return scores, counts


def importance_map(estimator: Pipeline) -> dict[str, float]:
    model = estimator.named_steps["model"]
    values = getattr(model, "feature_importances_", np.zeros(len(feature_names())))
    return {name: float(value) for name, value in zip(feature_names(), values)}


def confusion_plot(y_true: np.ndarray, probability: np.ndarray, title: str, filename: str) -> None:
    predicted = (probability >= 0.5).astype(int)
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.4, 4.6), constrained_layout=True)
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Negative (0)", "Positive (1)"],
        yticklabels=["Negative (0)", "Positive (1)"], ax=ax,
    )
    ax.set(title=title, xlabel="Predicted", ylabel="Actual")
    save_figure(fig, filename)


def importance_plot(record: dict[str, Any], filename: str) -> None:
    values = pd.Series(record["named_importances"]).sort_values().tail(16)
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    ax.barh(values.index, values.values, color=sns.color_palette("Blues", n_colors=len(values)))
    ax.set(
        title=f"Named importances — {record['model']}, {record['cut']}, {record['fit']}",
        xlabel="Importance",
    )
    save_figure(fig, filename)


def age_error_table(age: pd.Series, y_true: np.ndarray, probability: np.ndarray) -> list[dict[str, Any]]:
    bins = [18, 30, 40, 50, 60, 70, 80, 90, 101]
    labels = ["18–29", "30–39", "40–49", "50–59", "60–69", "70–79", "80–89", "90–100"]
    age_groups = pd.cut(age, bins=bins, labels=labels, right=False, include_lowest=True).astype(object)
    age_groups = pd.Series(age_groups, index=age.index).where(age.notna(), "Missing / Out of range")
    errors = ((probability >= 0.5).astype(int) != y_true)
    result = []
    for label in labels + ["Missing / Out of range"]:
        mask = age_groups.to_numpy() == label
        n = int(mask.sum())
        error_count = int(errors[mask].sum()) if n else 0
        result.append({
            "age_group": label,
            "n": n,
            "errors": error_count,
            "error_rate": float(error_count / n) if n else None,
        })
    return result


def age_error_plot(rows: list[dict[str, Any]], cut: str) -> None:
    cells = []
    for row in rows:
        rate = "null" if row["error_rate"] is None else f"{row['error_rate']:.3f}"
        cells.append([row["model"], row["fit"], row["age_group"], row["n"], row["errors"], rate])
    fig, ax = plt.subplots(figsize=(10, max(5, 0.23 * len(cells) + 2)), constrained_layout=True)
    ax.axis("off")
    table = ax.table(
        cellText=cells,
        colLabels=["Model", "Fit", "Age group", "N", "Errors", "Error rate"],
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1, 1.2)
    for (row_number, _column_number), cell in table.get_celld().items():
        if row_number == 0:
            cell.set_facecolor(BLUE)
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#deebf7" if row_number % 2 else "#f7fbff")
    ax.set_title(f"Age errors — {cut}", pad=16)
    save_figure(fig, f"age_errors_{cut.replace('/', '_')}.png")


def draw_eda(data: dict[str, Any], y: np.ndarray) -> None:
    numeric = data["numeric"]

    # Chart 1: class observations and the requested majority-class reference.
    totals = pd.Series(y).value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    bars = ax.bar(["Negative (0)", "Positive (1)"], totals.values, color=[LIGHT_BLUE, BLUE])
    ax.bar_label(bars, padding=4)
    ax.axhline(
        0.651 * len(y), color=CHARCOAL, linestyle="--", linewidth=1.8,
        label="65.1% reference of total observations",
    )
    ax.set(title="Class totals", ylabel="Observations")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    save_figure(fig, "eda_class_totals.png")

    # Chart 2: feature densities with charcoal median markers.
    fig, axes = plt.subplots(4, 2, figsize=(11, 13), constrained_layout=True)
    for ax, column in zip(axes.flat, FEATURES):
        values = numeric[column].dropna()
        if values.nunique() > 1:
            sns.kdeplot(values, fill=True, color=BLUE, linewidth=1.4, cut=0, ax=ax)
        if len(values):
            median = float(values.median())
            ax.axvline(median, color=CHARCOAL, linewidth=2, label=f"Median {median:g}")
            ax.legend(frameon=False, loc="best")
        if column == "Blood Pressure" and len(values):
            low, high = values.quantile([0.01, 0.99])
            if low < high:
                ax.set_xlim(low, high)
        ax.set(title=column, xlabel="Value", ylabel="Density")
    fig.suptitle("Feature densities with charcoal medians")
    save_figure(fig, "eda_feature_densities.png")

    # Chart 3: masked lower triangle of Kendall correlations.
    corr_data = numeric.copy()
    corr_data["Outcome"] = y
    corr = corr_data.corr(method="kendall")
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(11, 9), constrained_layout=True)
    sns.heatmap(
        corr, mask=mask, cmap="Blues", vmin=-1, vmax=1, center=0,
        annot=True, fmt=".2f", square=True, ax=ax,
        cbar_kws={"label": "Kendall tau"},
    )
    ax.set_title("Masked lower-triangle Kendall correlations")
    save_figure(fig, "eda_kendall_lower.png")

    # Chart 4: mean BMI and positive rate by pregnancy count.
    frame = pd.DataFrame({
        "Pregnancies": numeric["Pregnancies"],
        "BMI": numeric["BMI"],
        "Positive": y,
    }).dropna(subset=["Pregnancies"])
    grouped = frame.groupby("Pregnancies", observed=True).agg(
        mean_bmi=("BMI", "mean"), positive_rate=("Positive", "mean"), n=("Positive", "size"),
    ).reset_index()
    fig, ax = plt.subplots(figsize=(13, 7), constrained_layout=True)
    bars = ax.bar(
        grouped["Pregnancies"], grouped["mean_bmi"],
        color=BLUE, width=0.72, label="Mean BMI",
    )
    ax.bar_label(bars, fmt="%.1f", padding=8, fontsize=8)
    ax.set(title="BMI and positive rate by pregnancy count", xlabel="Pregnancies", ylabel="Mean BMI")
    ax.set_ylim(0, float(grouped["mean_bmi"].max()) * 1.18)
    ax.set_xticks(grouped["Pregnancies"])
    ax.tick_params(axis="x", labelrotation=0, pad=7)
    ax.margins(x=0.06)
    ax.grid(False, axis="y")
    ax2 = ax.twinx()
    line2 = ax2.plot(
        grouped["Pregnancies"], grouped["positive_rate"],
        marker="s", color=LIGHT_BLUE, linewidth=2, label="Positive rate",
    )
    ax2.set_ylabel("Positive rate")
    ax2.set_ylim(0, 1.12)
    ax2.margins(x=0.06)
    ax2.grid(False, axis="y")
    ax.legend(
        [bars, line2[0]], ["Mean BMI", "Positive rate"],
        frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
    )
    save_figure(fig, "eda_bmi_pregnancy_rate.png")


def draw_curve(rows: list[dict[str, Any]], title: str, filename: str) -> None:
    trees = [row["trees"] for row in rows]
    losses = [row["log_loss"] for row in rows]
    fig, ax = plt.subplots(figsize=(8, 5.3), constrained_layout=True)
    ax.plot(trees, losses, color=BLUE, marker="o", linewidth=2, label="Curve sample log loss")
    ax.set_xticks(CURVE_TREES)
    ax.set(xlabel="Number of trees", ylabel="Log loss", title=title)
    ax.margins(x=0.18, y=0.25)
    for index, (tree, loss) in enumerate(zip(trees, losses)):
        offset = (0, 11 if index % 2 == 0 else -17)
        ax.annotate(
            f"{loss:.3f}", (tree, loss), xytext=offset, textcoords="offset points",
            ha="center", va="bottom" if offset[1] > 0 else "top",
        )
    ax.legend(loc="best", frameon=False)
    save_figure(fig, filename)


def curve_losses(
    model_name: str,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_hold: pd.DataFrame,
    y_hold: np.ndarray,
) -> list[dict[str, Any]]:
    if model_name == "XGBoost":
        curve_params = {
            **baseline_params(model_name),
            **params,
            "n_estimators": 50,
            "random_state": SEED,
            "n_jobs": 1,
        }
        preprocessing = Pipeline([
            ("mask_and_flags", MaskAndFlags()),
            ("median", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        train_x = preprocessing.fit_transform(X_train)
        hold_x = preprocessing.transform(X_hold)
        model = XGBClassifier(**curve_params)
        model.fit(train_x, y_train, eval_set=[(hold_x, y_hold)], verbose=False)
        losses = model.evals_result()["validation_0"]["logloss"]
        return [{"trees": tree, "log_loss": float(losses[tree - 1])} for tree in CURVE_TREES]

    rows = []
    for tree_count in CURVE_TREES:
        curve_params = {
            **baseline_params(model_name),
            **params,
            "n_estimators": tree_count,
            "random_state": SEED,
            "n_jobs": 1,
        }
        estimator = make_pipeline("Random Forest", curve_params)
        estimator.fit(X_train, y_train)
        probability = estimator.predict_proba(X_hold)[:, 1]
        loss = log_loss(y_hold, np.column_stack([1 - probability, probability]), labels=[0, 1])
        rows.append({"trees": tree_count, "log_loss": float(loss)})
    return rows


def search_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    group_train: np.ndarray,
) -> tuple[Pipeline, dict[str, Any], dict[str, Any]]:
    base = make_pipeline(model_name)
    parameter_distributions = {f"model__{key}": values for key, values in distributions(model_name).items()}
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=parameter_distributions,
        n_iter=25,
        scoring="neg_log_loss",
        n_jobs=1,
        cv=cv,
        random_state=SEED,
        refit=True,
        return_train_score=False,
        error_score="raise",
    )
    search.fit(X_train, y_train, groups=group_train)
    best_model_params = {
        key.removeprefix("model__"): value
        for key, value in search.best_params_.items()
    }
    trial_rows = []
    for index, candidate in enumerate(search.cv_results_["params"], start=1):
        trial_rows.append({
            "draw": index,
            "parameters": {
                key.removeprefix("model__"): value
                for key, value in candidate.items()
            },
            "mean_cv_log_loss": float(-search.cv_results_["mean_test_score"][index - 1]),
            "std_cv_log_loss": float(search.cv_results_["std_test_score"][index - 1]),
        })
    search_record = {
        "best_parameters": best_model_params,
        "best_mean_cv_log_loss": float(-search.best_score_),
        "draws": trial_rows,
        "n_iter": 25,
        "folds": 5,
        "scoring": "neg_log_loss",
    }
    return search.best_estimator_, best_model_params, search_record


def fitted_record(
    model_name: str,
    cut: str,
    fit_name: str,
    estimator: Pipeline,
    y_test: np.ndarray,
    probability: np.ndarray,
    fit_rows: int,
    test_rows: int,
    tuned_parameters: dict[str, Any] | None,
) -> dict[str, Any]:
    scores, counts = ten_scores(y_test, probability)
    model = estimator.named_steps["model"]
    booster_config = json.loads(model.get_booster().save_config()) if model_name == "XGBoost" else None
    return {
        "model": model_name,
        "cut": cut,
        "fit": fit_name,
        "scores": scores,
        "confusion_counts": counts,
        "fit_rows": fit_rows,
        "test_rows": test_rows,
        "resolved_settings": model.get_params(deep=True),
        "preprocessing_settings": {
            "masking_and_flags": "Age < 18 or > 100; zero BMI, Insulin, SkinThickness, BloodPressure, Glucose; flags appended before filling",
            "median_imputer": estimator.named_steps["median"].get_params(deep=True),
            "scaler": estimator.named_steps["scale"].get_params(deep=True),
        },
        "booster_config": booster_config,
        "named_importances": importance_map(estimator),
        "tuned_parameters": tuned_parameters,
    }


def main() -> None:
    data = load_clean_data()
    X = data["numeric_raw"]
    y = data["target"].to_numpy(dtype=int)
    groups = data["groups"].to_numpy(dtype=int)
    row_ids = data["row_ids"].to_numpy(dtype=int)
    all_indices = np.arange(len(y))

    # Nested grouped cuts: the 16% test is sampled from the 31% test.
    outer = GroupShuffleSplit(n_splits=1, test_size=0.31, random_state=SEED)
    _, test31 = next(outer.split(all_indices, y, groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.16 / 0.31, random_state=SEED)
    _, test16_local = next(inner.split(test31, y[test31], groups[test31]))
    test16 = test31[test16_local]
    tests = {"84/16": set(map(int, test16)), "69/31": set(map(int, test31))}
    trains = {cut: set(map(int, all_indices)) - test for cut, test in tests.items()}
    common_train = trains["69/31"]

    # One shared fifth of common-training groups is held only for curves.
    common_indices = np.asarray(sorted(common_train), dtype=int)
    group_split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    curve_train_local, curve_hold_local = next(
        group_split.split(common_indices, y[common_indices], groups[common_indices])
    )
    curve_train = set(map(int, common_indices[curve_train_local]))
    curve_hold = set(map(int, common_indices[curve_hold_local]))
    assert curve_hold.isdisjoint(tests["84/16"])
    assert curve_hold.isdisjoint(tests["69/31"])
    fit_indices = {cut: sorted(train - curve_hold) for cut, train in trains.items()}

    fit_records: list[dict[str, Any]] = []
    age_records: list[dict[str, Any]] = []
    searches: dict[str, Any] = {}
    tuned_settings: dict[tuple[str, str], dict[str, Any]] = {}
    curve_train_indices = np.asarray(sorted(curve_train), dtype=int)
    curve_hold_indices = np.asarray(sorted(curve_hold), dtype=int)
    curve_results: dict[str, Any] = {}

    for cut, test_set in tests.items():
        train_idx = np.asarray(fit_indices[cut], dtype=int)
        test_idx = np.asarray(sorted(test_set), dtype=int)
        group_train = groups[train_idx]
        y_test = y[test_idx]
        searches[cut] = {}
        for model_name in ["Random Forest", "XGBoost"]:
            baseline_params_for_model = baseline_params(model_name)
            baseline_estimator = make_pipeline(model_name, baseline_params_for_model)
            baseline_estimator.fit(X.iloc[train_idx], y[train_idx])
            baseline_probability = baseline_estimator.predict_proba(X.iloc[test_idx])[:, 1]

            tuned_estimator, tuned_parameters, search_record = search_model(
                model_name,
                X.iloc[train_idx],
                y[train_idx],
                group_train,
            )
            tuned_probability = tuned_estimator.predict_proba(X.iloc[test_idx])[:, 1]
            tuned_settings[(model_name, cut)] = tuned_parameters
            searches[cut][model_name] = search_record

            for fit_name, estimator, probability, sampled in [
                ("default", baseline_estimator, baseline_probability, None),
                ("tuned", tuned_estimator, tuned_probability, tuned_parameters),
            ]:
                record = fitted_record(
                    model_name, cut, fit_name, estimator, y_test, probability,
                    len(train_idx), len(test_idx), sampled,
                )
                fit_records.append(record)
                slug = f"{model_name.lower().replace(' ', '_')}_{cut.replace('/', '_')}_{fit_name}"
                confusion_plot(
                    y_test, probability,
                    f"Actual and predicted — {model_name}, {cut}, {fit_name}",
                    f"confusion_{slug}.png",
                )
                importance_plot(record, f"importance_{slug}.png")
                rows = age_error_table(
                    data["numeric"].iloc[test_idx]["Age"], y_test, probability,
                )
                age_records.extend({"model": model_name, "cut": cut, "fit": fit_name, **row} for row in rows)

        # Each cut/model/fit has its own curve settings, but shares the exact
        # same held-out curve sample. The curve sample never enters either search.
        curve_results[cut] = {}
        for model_name in ["Random Forest", "XGBoost"]:
            curve_results[cut][model_name] = {}
            for fit_name in ["default", "tuned"]:
                params = baseline_params(model_name) if fit_name == "default" else tuned_settings[(model_name, cut)]
                rows = curve_losses(
                    model_name,
                    params,
                    X.iloc[np.asarray(sorted(set(fit_indices[cut]) - curve_hold), dtype=int)],
                    y[np.asarray(sorted(set(fit_indices[cut]) - curve_hold), dtype=int)],
                    X.iloc[curve_hold_indices],
                    y[curve_hold_indices],
                )
                curve_results[cut][model_name][fit_name] = rows
                slug = f"{model_name.lower().replace(' ', '_')}_{cut.replace('/', '_')}_{fit_name}"
                draw_curve(rows, f"Curve-sample log loss — {model_name}, {cut}, {fit_name}", f"log_loss_curve_{slug}.png")

    for cut in tests:
        cut_rows = [row for row in age_records if row["cut"] == cut]
        age_error_plot(cut_rows, cut)

    draw_eda(data, y)

    # Include every matching original group, all fit records, searches and curves.
    matched_groups: dict[int, list[int]] = {}
    for index, group in enumerate(groups):
        matched_groups.setdefault(int(group), []).append(int(row_ids[index]))
    matched = [rows for rows in matched_groups.values() if len(rows) > 1]
    result = {
        "experiment": {
            "seed": SEED,
            "models": ["Random Forest", "XGBoost"],
            "randomized_search_draws_per_cut_model": 25,
            "stratified_group_folds": 5,
            "search_selection_metric": "log loss; lower is better",
            "weighting": "uniform; no class or sample weights",
            "threads": 1,
            "curve_group_fraction": 0.20,
            "curve_rows": [int(row_ids[i]) for i in sorted(curve_hold)],
            "test_and_fit_rows": {
                cut: {
                    "train_rows_before_curve_reservation": len(trains[cut]),
                    "fit_rows_after_curve_reservation": len(fit_indices[cut]),
                    "test_rows": len(tests[cut]),
                }
                for cut in tests
            },
            "row_15": {
                cut: ("test" if 15 in [int(row_ids[i]) for i in tests[cut]] else "train")
                for cut in tests
            },
            "row_91": {
                cut: ("test" if 91 in [int(row_ids[i]) for i in tests[cut]] else "train")
                for cut in tests
            },
            "matching_original_groups": matched,
        },
        "searches": searches,
        "fits": fit_records,
        "age_errors": age_records,
        "curve_log_loss": curve_results,
        "visuals_300_dpi": [path.relative_to(ROOT).as_posix() for path in sorted(VISUALS.glob("*.png"))],
    }
    SUMMARY_PATH.write_text(
        json.dumps(json_safe(result), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # Every printed path is relative to the script directory; no machine paths.
    relative_workbook = Path(os.path.relpath(data["workbook_path"], start=ROOT)).as_posix()
    print(relative_workbook)
    print(SUMMARY_PATH.relative_to(ROOT).as_posix())
    for path in sorted(VISUALS.glob("*.png")):
        print(path.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()