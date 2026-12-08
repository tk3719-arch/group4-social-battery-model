"""Local random-forest residual experiment using the existing v2 user split.

Run from the repository root: python -m analysis.fatigue_v2_forest
The previously viewed test users are used for an exploratory comparison only.
"""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, ParameterGrid

from analysis.fatigue_v2 import OUT, ROOT, SOURCE, TREE_FEATURES, prepare, predict_v2, scores


SEED = 42
MODEL = ROOT / "model" / "fatigue_v2_forest.joblib"


def main():
    earlier = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if source_hash != earlier["source_sha256"]:
        raise ValueError("V2 source data changed since the tree comparison")
    data = prepare()
    split = earlier["split"]
    train = data[data["user_id"].isin(split["train_users"])].copy()
    test = data[data["user_id"].isin(split["test_users"])].copy()
    if len(train) != 294 or len(test) != 126 or set(train.user_id) & set(test.user_id):
        raise ValueError("Expected the original 294/126 user-held-out split")

    cv = GroupKFold(n_splits=5)
    grid = ParameterGrid({
        "max_depth": [3, 5, None],
        "min_samples_leaf": [5, 15],
        "max_features": [0.7, 1.0],
    })
    candidates = []
    for params in grid:
        fold_mae = []
        for fit_idx, val_idx in cv.split(train, groups=train["user_id"]):
            fit, val = train.iloc[fit_idx], train.iloc[val_idx]
            forest = RandomForestRegressor(
                n_estimators=150, random_state=SEED, n_jobs=1, **params
            )
            forest.fit(
                fit[list(TREE_FEATURES)],
                fit["fatigue_score"] - fit["v1_prediction"],
            )
            fold_mae.append(mean_absolute_error(val["fatigue_score"], predict_v2(forest, val)))
        candidates.append({**params, "cv_mae": float(np.mean(fold_mae))})

    chosen = min(candidates, key=lambda row: (row["cv_mae"],
                                               row["max_depth"] or 999,
                                               -row["min_samples_leaf"],
                                               -row["max_features"]))
    params = {key: chosen[key] for key in ("max_depth", "min_samples_leaf", "max_features")}
    forest = RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=1, **params)
    forest.fit(train[list(TREE_FEATURES)], train["fatigue_score"] - train["v1_prediction"])
    prediction = predict_v2(forest, test)

    previous_predictions = pd.read_csv(OUT / "test_predictions.csv")
    expected = list(zip(previous_predictions.user_id, previous_predictions.date))
    actual = list(zip(test.user_id, test.date))
    if expected != actual:
        raise ValueError("Test row order differs from earlier tree predictions")

    result = {
        "source_sha256": source_hash,
        "split": split,
        "features": TREE_FEATURES,
        "method": "150-tree random forest predicts fixed-v1 regression residuals",
        "selection": {"method": "5-fold GroupKFold on training users, lowest mean MAE",
                      "selected": chosen, "candidates": candidates},
        "test": {
            "v1_regression": earlier["test"]["v1_regression"],
            "v1_plus_single_tree": earlier["test"]["v1_plus_tree"],
            "v1_plus_random_forest": scores(test, prediction),
        },
        "interpretation": "Exploratory comparison: the same test set was previously inspected.",
    }
    (OUT / "forest_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    previous_predictions["forest_prediction"] = prediction
    previous_predictions["forest_nudge"] = (prediction >= 7).astype(int)
    previous_predictions.to_csv(OUT / "forest_test_predictions.csv", index=False)
    joblib.dump({"estimator": forest, "features": TREE_FEATURES,
                 "v1_model": "model.fatigue_v1", "source_sha256": source_hash}, MODEL)
    saved = joblib.load(MODEL)
    if not np.allclose(prediction, predict_v2(saved["estimator"], test), atol=1e-12):
        raise AssertionError("Saved forest differs from reported predictions")
    print(json.dumps({"selected": chosen, "test": result["test"]}, indent=2))


if __name__ == "__main__":
    main()
