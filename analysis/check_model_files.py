"""Check the packaged model files against the statsmodels fit.

For every logged person-day, model/fatigue_v1.py must give the same
prediction as analysis/fatigue_model.py's v1 fit, and model/nudge_rule.py
the same decision. Prints how many match.

Usage: python analysis/check_model_files.py
"""

import sys
from pathlib import Path

import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

import fatigue_model as fit  # noqa: E402
from model.fatigue_v1 import day_features, predict_fatigue  # noqa: E402
from model.nudge_rule import decide  # noqa: E402


def main():
    table = fit.load()
    fitted = smf.ols(fit.FORMULA, data=table).fit().fittedvalues
    interactions = fit.pd.read_csv(fit.DATA / "interactions.csv", parse_dates=["date"])

    same_prediction = same_decision = 0
    for i, row in table.iterrows():
        day = interactions[(interactions["Name"] == row["Name"]) & (interactions["date"] == row["date"])]
        features = day_features(list(zip(day["type"], day["duration_min"])), row["date"].dayofweek >= 5)
        predicted = predict_fatigue(features)
        expected_decision = "nudge" if fitted[i] >= fit.TIRED_AT else "stay quiet"
        same_prediction += abs(predicted - fitted[i]) < 1e-9
        same_decision += decide(predicted) == expected_decision
        print(f"{row['Name']:7} {row['date']:%Y-%m-%d}  predicted {predicted:6.3f}  {decide(predicted)}")

    print(f"\nPredictions matching the fit: {same_prediction}/{len(table)}")
    print(f"Decisions matching the fit:   {same_decision}/{len(table)}")
    if same_prediction != len(table) or same_decision != len(table):
        raise SystemExit("model files do not match the fit")


if __name__ == "__main__":
    main()
