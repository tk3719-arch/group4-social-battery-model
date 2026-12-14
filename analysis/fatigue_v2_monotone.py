"""Refit V2 so that more interaction time never lowers the fatigue estimate.

Why: the forest in model/fatigue_v2_forest.py corrects the v1 regression, and
72% of its splits' weight is on v1's own prediction. v1 has no ceiling, so the
correction has to grow as a day gets longer, and it grows in steps. Where a
step is bigger than what the extra minutes add, a longer lecture lowers the
estimate. This script counts how often that happens on the held-out days.

What changes:
1. The regression is refit on the 294 synthetic training days (v1's slopes
   came from 8 pilot days). The slopes for interaction count and the academic
   and work day shares may not go below zero. The social slope may not go
   below the personality rule's rate (model/personality.py), so an extrovert's
   discount can never outweigh it.
2. The forest corrects that regression and sees only the eight inputs that
   are not about interactions.

Same data, same user-held-out split and same 126 held-out days as the tree
and forest experiments. Forest settings are chosen by grouped cross validation
inside the training users.

Run from the repository root: python -m analysis.fatigue_v2_monotone
"""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, ParameterGrid

from analysis.fatigue_v2 import OUT, ROOT, SOURCE, TREE_FEATURES, prepare, predict_v2, scores
from model import fatigue_v2_monotone as served
from model.fatigue_v2_monotone import FEATURES, INTERACTION_FEATURES, LIFESTYLE_FEATURES
from model.personality import POINTS_PER_SOCIAL_HOUR


SEED = 42
MODEL = served.MODEL_PATH
OLD_FOREST = ROOT / "model" / "fatigue_v2_forest.joblib"
HOURS_PER_DAY = 24
# Lowest slope each interaction input may take.
SLOPE_FLOOR = {"interaction_count": 0.0, "academic_day_share": 0.0, "work_day_share": 0.0,
               "social_day_share": POINTS_PER_SOCIAL_HOUR * HOURS_PER_DAY}
# Extra minutes tried on every held-out day when counting drops.
EXTRA_MINUTES = tuple(range(5, 245, 5))
SHARE_OF = {"Friend": "social_day_share", "Lecture": "academic_day_share", "Work shift": "work_day_share"}


def fit_regression(frame):
    """Least squares on all twelve inputs, interaction slopes held at or above their floor."""
    design = np.column_stack([np.ones(len(frame)), frame[list(FEATURES)].to_numpy(float)])
    lowest = np.array([-np.inf] + [SLOPE_FLOOR.get(name, -np.inf) for name in FEATURES])
    solution = lsq_linear(design, frame["fatigue_score"].to_numpy(float), bounds=(lowest, np.inf))
    if not solution.success:
        raise RuntimeError("The regression did not converge")
    weights = np.maximum(solution.x, lowest)     # the solver may stop a hair inside a bound
    return float(weights[0]), dict(zip(FEATURES, map(float, weights[1:])))


def regression(frame, intercept, slopes):
    return intercept + sum(slopes[name] * frame[name].to_numpy(float) for name in FEATURES)


def fit_model(frame, params):
    intercept, slopes = fit_regression(frame)
    forest = RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=1, **params)
    forest.fit(frame[list(LIFESTYLE_FEATURES)], frame["fatigue_score"] - regression(frame, intercept, slopes))
    return intercept, slopes, forest


def raw(frame, model):
    intercept, slopes, forest = model
    return regression(frame, intercept, slopes) + forest.predict(frame[list(LIFESTYLE_FEATURES)])


def drops(frame, predict):
    """How often adding interaction time to a held-out day lowers a model's estimate."""
    found = {}
    for kind, share in SHARE_OF.items():
        longer = []
        for minutes in (0, *EXTRA_MINUTES):
            day = frame.copy()
            day[share] = (day[share] + minutes / 1440).round(4)
            if "v1_prediction" in day:
                day["v1_prediction"] = day["v1_prediction"] + minutes / 1440 * V1_SLOPE[share]
            longer.append(predict(day))
        path = np.column_stack(longer)                       # one row per day, one column per step
        fall = np.maximum.accumulate(path, axis=1) - path    # how far below an earlier, shorter day
        found[kind] = {"days_with_a_drop": int((fall.max(axis=1) > 1e-9).sum()),
                       "largest_drop": float(fall.max()), "days": int(len(frame)),
                       "longest_extra_minutes": EXTRA_MINUTES[-1]}
    return found


def main():
    earlier = json.loads((OUT / "forest_results.json").read_text(encoding="utf-8"))
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if source_hash != earlier["source_sha256"]:
        raise ValueError("V2 source data changed since the forest comparison")
    data = prepare()
    split = earlier["split"]
    train = data[data["user_id"].isin(split["train_users"])].copy()
    test = data[data["user_id"].isin(split["test_users"])].copy()
    if len(train) != 294 or len(test) != 126 or set(train.user_id) & set(test.user_id):
        raise ValueError("Expected the original 294/126 user-held-out split")

    cv = GroupKFold(n_splits=5)
    grid = ParameterGrid({"max_depth": [3, 5, None], "min_samples_leaf": [5, 10, 20, 30],
                          "max_features": [0.7, 1.0]})
    candidates = []
    for params in grid:
        fold_mae = []
        for fit_idx, val_idx in cv.split(train, groups=train["user_id"]):
            fit, val = train.iloc[fit_idx], train.iloc[val_idx]
            fold_mae.append(mean_absolute_error(
                val["fatigue_score"], np.clip(raw(val, fit_model(fit, params)), 1, 10)))
        candidates.append({**params, "cv_mae": float(np.mean(fold_mae))})
    # Reference points on the same folds: the regression alone, and the forest now served.
    regression_cv, old_cv = [], []
    old_params = {key: earlier["selection"]["selected"][key]
                  for key in ("max_depth", "min_samples_leaf", "max_features")}
    for fit_idx, val_idx in cv.split(train, groups=train["user_id"]):
        fit, val = train.iloc[fit_idx], train.iloc[val_idx]
        intercept, slopes = fit_regression(fit)
        regression_cv.append(mean_absolute_error(
            val["fatigue_score"], np.clip(regression(val, intercept, slopes), 1, 10)))
        old = RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=1, **old_params)
        old.fit(fit[list(TREE_FEATURES)], fit["fatigue_score"] - fit["v1_prediction"])
        old_cv.append(mean_absolute_error(val["fatigue_score"], predict_v2(old, val)))

    chosen = min(candidates, key=lambda row: (row["cv_mae"], row["max_depth"] or 999,
                                               -row["min_samples_leaf"], -row["max_features"]))
    params = {key: chosen[key] for key in ("max_depth", "min_samples_leaf", "max_features")}
    model = fit_model(train, params)
    intercept, slopes, forest = model
    prediction = np.clip(raw(test, model), 1, 10)

    old_forest = joblib.load(OLD_FOREST)["estimator"]
    result = {
        "source_sha256": source_hash,
        "split": split,
        "features": FEATURES,
        "forest_features": LIFESTYLE_FEATURES,
        "method": "bounded regression on 12 inputs + 150-tree forest on its error from 8 non-interaction inputs",
        "regression": {"intercept": intercept, "slopes": slopes, "slope_floor": SLOPE_FLOOR,
                       "fatigue_per_hour": {name: slopes[name] / HOURS_PER_DAY
                                            for name in INTERACTION_FEATURES if name.endswith("share")}},
        "selection": {"method": "5-fold GroupKFold on training users, lowest mean MAE",
                      "selected": chosen, "candidates": candidates,
                      "same_folds": {"bounded_regression_alone": float(np.mean(regression_cv)),
                                     "v1_plus_random_forest": float(np.mean(old_cv))}},
        "test": {**earlier["test"],
                 "bounded_regression_alone": scores(test, np.clip(regression(test, intercept, slopes), 1, 10)),
                 "v2_monotone": scores(test, prediction)},
        "drops_when_time_is_added": {
            "v1_plus_random_forest": drops(test, lambda day: predict_v2(old_forest, day)),
            "v2_monotone": drops(test.drop(columns="v1_prediction"),
                                 lambda day: np.clip(raw(day, model), 1, 10)),
        },
        "interpretation": "Exploratory comparison: the same test set was previously inspected.",
    }
    (OUT / "monotone_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    predictions = pd.read_csv(OUT / "forest_test_predictions.csv")
    if list(zip(predictions.user_id, predictions.date)) != list(zip(test.user_id, test.date)):
        raise ValueError("Test row order differs from the forest predictions")
    predictions["monotone_raw"] = raw(test, model)
    predictions["monotone_prediction"] = prediction
    predictions["monotone_nudge"] = (prediction >= 7).astype(int)
    predictions.to_csv(OUT / "monotone_test_predictions.csv", index=False)

    joblib.dump({"intercept": intercept, "coefficients": slopes, "estimator": forest,
                 "features": FEATURES, "forest_features": LIFESTYLE_FEATURES,
                 "source_sha256": source_hash}, MODEL)
    served.fitted.cache_clear()
    again = [served.predict_fatigue({name: row[name] for name in FEATURES})
             for row in test[list(FEATURES)].to_dict("records")]
    if not np.allclose(prediction, again, atol=1e-12):
        raise AssertionError("Saved model differs from reported predictions")

    write_report(result)
    print(json.dumps({"selected": chosen, "regression": result["regression"],
                      "test": result["test"], "drops": result["drops_when_time_is_added"]}, indent=2))


def write_report(result):
    test, picked = result["test"], result["selection"]["selected"]
    names = [("V1 regression", "v1_regression"), ("V1 + single tree", "v1_plus_single_tree"),
             ("V1 + forest (served before)", "v1_plus_random_forest"),
             ("New regression alone", "bounded_regression_alone"),
             ("**New regression + lifestyle forest**", "v2_monotone")]
    rows = [("Fatigue MAE", lambda s: f"{s['mae']:.2f}"), ("Fatigue RMSE", lambda s: f"{s['rmse']:.2f}"),
            ("R²", lambda s: f"{s['r2']:.2f}"),
            ("Recharge accuracy", lambda s: f"{s['nudge_accuracy']:.1%}"),
            ("Recharge precision", lambda s: f"{s['nudge_precision']:.1%}"),
            ("Recharge recall", lambda s: f"{s['nudge_recall']:.1%}"),
            ("False recharge alerts", lambda s: str(s["confusion_matrix_tn_fp_fn_tp"][1])),
            ("Missed recharge days", lambda s: str(s["confusion_matrix_tn_fp_fn_tp"][2]))]
    L = ["# V2 where more interaction time never lowers fatigue", "",
         "`python -m analysis.fatigue_v2_monotone` reproduces every number here.", "",
         "## The problem", "",
         "The forest served before corrects the v1 regression, mostly from v1's own number. v1 has no "
         "ceiling, so the correction grows as the day gets longer, and a forest can only change in steps. "
         "Where a step is larger than what the extra minutes add, a longer day gets a lower estimate.", "",
         f"Each of the 126 held-out days was lengthened in 5-minute steps up to "
         f"{EXTRA_MINUTES[-1]} extra minutes of one interaction type:", "",
         "| Time added to | Model | Days where the estimate fell at some step | Largest fall (fatigue points) |",
         "|---|---|---:|---:|"]
    for kind in SHARE_OF:
        for label, key in [("V1 + forest (served before)", "v1_plus_random_forest"),
                           ("New regression + lifestyle forest", "v2_monotone")]:
            d = result["drops_when_time_is_added"][key][kind]
            L.append(f"| {kind} | {label} | {d['days_with_a_drop']} of {d['days']} | {d['largest_drop']:.2f} |")
    slopes, per_hour = result["regression"]["slopes"], result["regression"]["fatigue_per_hour"]
    at_limit = [name for name, floor in result["regression"]["slope_floor"].items() if slopes[name] <= floor + 1e-9]
    L += ["", "## The change", "",
          "1. The regression is refit on the 294 synthetic training days. The slopes for interaction count and "
          "the academic and work shares may not go below zero; the social slope may not go below "
          f"{POINTS_PER_SOCIAL_HOUR} fatigue points per hour, the size of the personality rule, so an "
          "extrovert's discount cannot outweigh it.",
          "2. The forest corrects that regression and sees only the eight inputs that are not about "
          "interactions, so it cannot undo the interaction effect.", "",
          "| Input | Fitted effect on fatigue |", "|---|---:|",
          f"| One more interaction | {slopes['interaction_count']:+.2f} |",
          f"| One more social hour | {per_hour['social_day_share']:+.2f} |",
          f"| One more academic hour | {per_hour['academic_day_share']:+.2f} |",
          f"| One more work hour | {per_hour['work_day_share']:+.2f} |", "",
          ("None of the four limits was reached: the fitted slopes are above them." if not at_limit else
           "At its limit: " + ", ".join(at_limit) + "."), "",
          f"The forest has 150 trees, at least {picked['min_samples_leaf']} days per leaf, depth "
          f"{picked['max_depth'] or 'unlimited'}, and uses {picked['max_features']:.0%} of its inputs at each split. "
          f"It was chosen from {len(result['selection']['candidates'])} settings by five-fold cross validation "
          f"grouped by user inside the training users (MAE {picked['cv_mae']:.2f}; on the same folds the "
          f"regression alone gets {result['selection']['same_folds']['bounded_regression_alone']:.2f} and the "
          f"forest served before {result['selection']['same_folds']['v1_plus_random_forest']:.2f}).", "",
          "## Same 126 held-out days (users U02, U06 and U09)", "",
          "| Held-out measure | " + " | ".join(label for label, _ in names) + " |",
          "|---|" + "---:|" * len(names)]
    for label, cell in rows:
        L.append(f"| {label} | " + " | ".join(cell(test[key]) for _, key in names) + " |")
    L += ["", "The data is synthetic, and these test days were already viewed in the tree and forest "
              "experiments, so this is not a fresh estimate of how the model does on real users.", "",
          "Exact numbers are in `monotone_results.json`, test rows in `monotone_test_predictions.csv`, and the "
          "fitted model in `model/fatigue_v2_monotone.joblib` (load it only from a trusted local file).", ""]
    (OUT / "monotone_report.md").write_text("\n".join(L), encoding="utf-8")


# v1's slopes, to move v1's own prediction along when a day is lengthened.
from model.fatigue_v1 import COEFFICIENTS as V1_SLOPE  # noqa: E402


if __name__ == "__main__":
    main()
