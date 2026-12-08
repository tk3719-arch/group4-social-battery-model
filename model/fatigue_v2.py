"""Predict fatigue with the fixed v1 regression plus a fitted residual tree.

Pass a dictionary with the five v1 inputs and seven additional v2 inputs:
sleep_hours, caffeine_mg, exercise, stress_1to5, downtime,
high_screen_time, and long_commute. Use model.nudge_rule.decide on the result.
"""

import json
from pathlib import Path

from model.fatigue_v1 import predict_fatigue as predict_v1


TREE_PATH = Path(__file__).with_name("fatigue_v2_tree.json")


def predict_fatigue(features):
    """Return a 1–10 fatigue estimate for a user-day."""
    artifact = json.loads(TREE_PATH.read_text(encoding="utf-8"))
    baseline = predict_v1(features)
    values = {**features, "v1_prediction": baseline}
    tree = artifact["tree"]
    node = 0
    while tree["children_left"][node] != -1:
        feature = artifact["features"][tree["feature"][node]]
        node = (tree["children_left"][node]
                if values[feature] <= tree["threshold"][node]
                else tree["children_right"][node])
    return min(10.0, max(1.0, baseline + tree["value"][node]))
