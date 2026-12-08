"""Fit a small residual tree on top of the fixed v1 fatigue regression.

The 30% test set consists of three complete simulated users. No test rows are
used for tree selection, fitting, or estimating the regression coefficients.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, ParameterGrid, train_test_split
from sklearn.tree import DecisionTreeRegressor

from model.fatigue_v1 import predict_fatigue


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "social-battery-data-v2" / "sb-data-v2" / "daily_log.csv"
OUT = ROOT / "analysis" / "v2"
MODEL = ROOT / "model" / "fatigue_v2_tree.json"
SEED = 42
THRESHOLD = 7
V1_FEATURES = (
    "interaction_count", "social_day_share", "academic_day_share",
    "work_day_share", "weekend_indicator",
)
TREE_FEATURES = (
    "v1_prediction", *V1_FEATURES, "sleep_hours", "caffeine_mg",
    "exercise", "stress_1to5", "downtime", "high_screen_time",
    "long_commute",
)


def prepare():
    data = pd.read_csv(SOURCE)
    required = (set(TREE_FEATURES) - {"v1_prediction", "weekend_indicator"}) | {
        "user_id", "date", "weekend", "fatigue_score", "needs_recharge"
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if data.duplicated(["user_id", "date"]).any():
        raise ValueError("Duplicate user-day rows")
    if data[sorted(required - {"user_id", "date"})].isna().any().any():
        raise ValueError("Missing model inputs or outcomes")
    if not data["fatigue_score"].between(1, 10).all():
        raise ValueError("fatigue_score must be between 1 and 10")
    if not (data["needs_recharge"] == (data["fatigue_score"] >= THRESHOLD)).all():
        raise ValueError("needs_recharge conflicts with fatigue_score")
    data["weekend_indicator"] = data["weekend"]
    data["v1_prediction"] = data.apply(
        lambda row: predict_fatigue({name: row[name] for name in V1_FEATURES}), axis=1
    )
    return data


def predict_v2(tree, frame):
    return np.clip(
        frame["v1_prediction"].to_numpy() + tree.predict(frame[list(TREE_FEATURES)]),
        1, 10,
    )


def scores(frame, prediction):
    actual = frame["fatigue_score"].to_numpy()
    truth = actual >= THRESHOLD
    decision = prediction >= THRESHOLD
    return {
        "mae": float(mean_absolute_error(actual, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(actual, prediction))),
        "r2": float(r2_score(actual, prediction)),
        "nudge_accuracy": float(accuracy_score(truth, decision)),
        "nudge_precision": float(precision_score(truth, decision, zero_division=0)),
        "nudge_recall": float(recall_score(truth, decision, zero_division=0)),
        "nudge_f1": float(f1_score(truth, decision, zero_division=0)),
        "confusion_matrix_tn_fp_fn_tp": confusion_matrix(truth, decision, labels=[False, True]).ravel().tolist(),
    }


def main():
    data = prepare()
    users = sorted(data["user_id"].unique())
    train_users, test_users = train_test_split(users, test_size=0.30, random_state=SEED)
    train = data[data["user_id"].isin(train_users)].copy()
    test = data[data["user_id"].isin(test_users)].copy()
    if len(train) != 294 or len(test) != 126 or len(data) != 420:
        raise ValueError("Expected 294 training and 126 test user-days")

    # Select complexity by mean user-held-out MAE within the training users.
    cv = GroupKFold(n_splits=5)
    grid = ParameterGrid({"max_depth": [1, 2, 3, 4, 5], "min_samples_leaf": [5, 10, 20, 30]})
    candidates = []
    for params in grid:
        fold_mae = []
        for fit_idx, val_idx in cv.split(train, groups=train["user_id"]):
            fit, val = train.iloc[fit_idx], train.iloc[val_idx]
            tree = DecisionTreeRegressor(random_state=SEED, **params)
            tree.fit(
                fit[list(TREE_FEATURES)],
                fit["fatigue_score"] - fit["v1_prediction"],
            )
            fold_mae.append(mean_absolute_error(val["fatigue_score"], predict_v2(tree, val)))
        candidates.append({**params, "cv_mae": float(np.mean(fold_mae))})
    chosen = min(candidates, key=lambda item: (item["cv_mae"], item["max_depth"], -item["min_samples_leaf"]))
    params = {key: chosen[key] for key in ("max_depth", "min_samples_leaf")}
    tree = DecisionTreeRegressor(random_state=SEED, **params)
    tree.fit(train[list(TREE_FEATURES)], train["fatigue_score"] - train["v1_prediction"])

    baseline = np.clip(test["v1_prediction"].to_numpy(), 1, 10)
    combined = predict_v2(tree, test)
    results = {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "synthetic_data": True,
        "split": {"method": "user-held-out", "random_state": SEED,
                  "train_users": sorted(train_users), "test_users": sorted(test_users),
                  "train_rows": len(train), "test_rows": len(test),
                  "train_fraction": len(train) / len(data), "test_fraction": len(test) / len(data)},
        "tree_features": TREE_FEATURES,
        "selection": {"method": "5-fold GroupKFold on training users", "selected": chosen,
                      "candidates": candidates},
        "test": {"v1_regression": scores(test, baseline), "v1_plus_tree": scores(test, combined)},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    predictions = test[["user_id", "date", "fatigue_score", "needs_recharge"]].copy()
    predictions["v1_prediction"] = baseline
    predictions["v2_prediction"] = combined
    predictions["v1_nudge"] = (baseline >= THRESHOLD).astype(int)
    predictions["v2_nudge"] = (combined >= THRESHOLD).astype(int)
    predictions.to_csv(OUT / "test_predictions.csv", index=False)
    artifact = {
        "description": "Residual tree added to fixed model/fatigue_v1.py regression",
        "features": TREE_FEATURES,
        "threshold": THRESHOLD,
        "tree": {
            "children_left": tree.tree_.children_left.tolist(),
            "children_right": tree.tree_.children_right.tolist(),
            "feature": tree.tree_.feature.tolist(),
            "threshold": tree.tree_.threshold.tolist(),
            "value": tree.tree_.value[:, 0, 0].tolist(),
        },
    }
    MODEL.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"split": results["split"], "selected": chosen, "test": results["test"]}, indent=2))


if __name__ == "__main__":
    main()
