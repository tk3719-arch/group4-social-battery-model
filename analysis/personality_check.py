"""Check the personality adjustment (model/personality.py).

1. Repeats the sum that turns the published trial result into the 0.12 points
   per social hour used in model/personality.py.
2. Reads each simulated user's personality. generate_data.py assigns one to
   every user and uses it to build fatigue, but leaves it out of the CSVs, so
   this script re-runs the generator (fixed seed) in a temporary folder and
   confirms the result matches the committed daily_log.csv.
3. Compares the simulation's own personality effect with the published one.
4. Scores the served V2 (model/fatigue_v2_monotone.py) with and without the
   adjustment on the same 126 held-out test days (users U02, U06 and U09).
   The adjustment is added before the estimate is held to 1-10, as the app does.

Run from the repository root: python -m analysis.personality_check
Writes analysis/v2/personality_check.md and personality_check.json.
"""

import contextlib
import io
import json
import os
import runpy
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from model.personality import POINTS_PER_SOCIAL_HOUR, adjust

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "social-battery-data-v2" / "sb-data-v2"
OUT = ROOT / "analysis" / "v2"
TIRED_AT = 7

# Jacques-Hamilton, Sun & Smillie (2019), Table 6 and the tiredness paragraph of the Results.
TRIAL = {
    "interaction_per_trait_point": -1.42,   # condition x trait extraversion on momentary tiredness (0-10), SE 0.50
    "trait_points_above_mean": 3.79, "sd_above_mean": 0.68,    # "above 3.79 (0.68 SD above the mean)"
    "trait_points_below_mean": 2.72, "sd_below_mean": 1.39,    # "below 2.72 (1.39 SD below the mean)"
    "social_minutes_per_hour": 21.02,       # minutes in social interactions in the past hour, act-extraverted group
    "waking_hours": 16,                     # ASSUMED length of a waking day
}


def published_rate():
    trait_sd = ((TRIAL["trait_points_above_mean"] - TRIAL["trait_points_below_mean"])
                / (TRIAL["sd_above_mean"] + TRIAL["sd_below_mean"]))
    per_sd = -TRIAL["interaction_per_trait_point"] * trait_sd      # tiredness points (0-10) per SD of the trait
    on_app_scale = per_sd * 9 / 10                                 # 0-10 has 10 steps, 1-10 has 9
    social_hours = TRIAL["social_minutes_per_hour"] / 60 * TRIAL["waking_hours"]
    return {"trait_sd": trait_sd, "per_sd_0_to_10": per_sd, "per_sd_1_to_10": on_app_scale,
            "social_hours_per_day": social_hours, "points_per_social_hour": on_app_scale / social_hours}


def simulated_people():
    """Each simulated user's personality, from a re-run of the team's generator."""
    committed = pd.read_csv(DATA / "daily_log.csv")
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as scratch:
        os.chdir(scratch)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                generated = runpy.run_path(str(DATA / "generate_data.py"))
            rerun = pd.read_csv("daily_log.csv")
        finally:
            os.chdir(here)
    if not rerun.equals(committed):
        raise ValueError("Re-running generate_data.py did not reproduce the committed daily_log.csv")
    return committed, {u["user_id"]: str(u["personality"]).lower() for u in generated["users"]}


def scores(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    tired, nudge = actual >= TIRED_AT, predicted >= TIRED_AT
    return {
        "mae": float(np.abs(actual - predicted).mean()),
        "rmse": float(np.sqrt(((actual - predicted) ** 2).mean())),
        "accuracy": float((tired == nudge).mean()),
        "caught": int((tired & nudge).sum()), "false_alarms": int((~tired & nudge).sum()),
        "missed": int((tired & ~nudge).sum()), "tired_days": int(tired.sum()), "days": int(len(actual)),
    }


def main():
    rate = published_rate()
    if round(rate["points_per_social_hour"], 2) != POINTS_PER_SOCIAL_HOUR:
        raise AssertionError("model/personality.py does not match the published numbers")

    daily, people = simulated_people()
    daily = daily.assign(personality=daily["user_id"].map(people), social_hours=daily["social_min"] / 60)
    by_type = daily.groupby("personality").agg(
        users=("user_id", "nunique"), days=("date", "count"), mean_fatigue=("fatigue_score", "mean"),
        social_hours=("social_hours", "mean"), tired_share=("needs_recharge", "mean"))

    # What the published effect would make of the same gap: introvert vs extrovert is 2 SD apart.
    typical_social = float(daily["social_hours"].mean())
    published_gap = 2 * POINTS_PER_SOCIAL_HOUR * typical_social
    simulated_gap = float(by_type.loc["introvert", "mean_fatigue"] - by_type.loc["extrovert", "mean_fatigue"])

    test = pd.read_csv(OUT / "monotone_test_predictions.csv").merge(
        daily[["user_id", "date", "personality", "social_hours"]], on=["user_id", "date"], validate="one_to_one")
    test["adjusted"] = [adjust(p, who, h) for p, who, h in
                        zip(test["monotone_raw"], test["personality"], test["social_hours"])]
    result = {
        "published_rate": rate, "points_per_social_hour_used": POINTS_PER_SOCIAL_HOUR,
        "simulated_people": people,
        "simulation_by_personality": by_type.round(3).reset_index().to_dict("records"),
        "introvert_minus_extrovert_gap": {"simulated": simulated_gap, "published_effect_at_typical_social_hours": published_gap,
                                          "typical_social_hours": typical_social},
        "test_all": {"v2": scores(test["fatigue_score"], test["monotone_prediction"]),
                     "v2_plus_personality": scores(test["fatigue_score"], test["adjusted"])},
        "test_by_user": {
            f"{user} ({rows['personality'].iloc[0]})": {
                "v2": scores(rows["fatigue_score"], rows["monotone_prediction"]),
                "v2_plus_personality": scores(rows["fatigue_score"], rows["adjusted"]),
                "mean_adjustment": float((rows["adjusted"] - rows["monotone_prediction"]).mean()),
            } for user, rows in test.groupby("user_id")},
    }
    (OUT / "personality_check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    L = ["# Personality adjustment: check", "",
         "`python -m analysis.personality_check` reproduces every number here. The evidence behind the adjustment is in "
         "[`analysis/personality_evidence.md`](../personality_evidence.md).", "",
         "## From the published trial to 0.12 points per social hour", "",
         "| Step | Value |", "|---|---|",
         f"| Condition x trait extraversion on momentary tiredness (0-10), per trait point (1-5 scale) | {TRIAL['interaction_per_trait_point']} |",
         f"| One standard deviation of trait extraversion, in trait points | {rate['trait_sd']:.2f} |",
         f"| Tiredness points (0-10) per standard deviation | {rate['per_sd_0_to_10']:.2f} |",
         f"| On this app's 1-10 scale (x 9/10) | {rate['per_sd_1_to_10']:.2f} |",
         f"| Social hours per day in the trial ({TRIAL['social_minutes_per_hour']} of every 60 minutes x {TRIAL['waking_hours']} waking hours, ASSUMED) | {rate['social_hours_per_day']:.1f} |",
         f"| **Fatigue points per social hour, per standard deviation** | **{rate['points_per_social_hour']:.2f}** |", "",
         "## The simulation's personality effect is much larger than the published one", "",
         "`generate_data.py` gives every simulated user a personality and uses it to build fatigue, but drops it from the "
         "CSVs, so no model trained on them can see it.", "",
         "| Personality | Simulated users | Days | Mean fatigue | Social hours a day | Days at 7+ |", "|---|---|---|---|---|---|"]
    for row in result["simulation_by_personality"]:
        L.append(f"| {row['personality']} | {row['users']} | {row['days']} | {row['mean_fatigue']:.2f} | "
                 f"{row['social_hours']:.2f} | {row['tired_share']:.0%} |")
    L += ["", f"Simulated introverts average {simulated_gap:.1f} fatigue points above simulated extroverts. The published "
              f"effect, at the simulation's typical {typical_social:.1f} social hours a day, is {published_gap:.1f} points. "
              "The simulated gap is an assumption the team wrote into the generator, not a finding.", "",
          "## V2 with and without the adjustment, same 126 held-out days", "",
          "V2 here is the model the app serves: the regression plus lifestyle forest in "
          "[`monotone_report.md`](monotone_report.md).", "",
          "| Test days | Model | Mean abs. error | RMSE | Nudge accuracy | Tired days caught | False alarms | Missed |",
          "|---|---|---|---|---|---|---|---|"]
    blocks = [("All three users", result["test_all"])] + list(result["test_by_user"].items())
    for label, block in blocks:
        for name, key in [("V2", "v2"), ("V2 + personality", "v2_plus_personality")]:
            s = block[key]
            L.append(f"| {label} | {name} | {s['mae']:.2f} | {s['rmse']:.2f} | {s['accuracy']:.1%} | "
                     f"{s['caught']} of {s['tired_days']} | {s['false_alarms']} | {s['missed']} |")
    L += ["", "The test set has one simulated user of each personality, so this shows direction only. These days were "
              "already used to compare the earlier models, and the data is synthetic.", ""]
    (OUT / "personality_check.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
