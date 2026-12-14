# Social Battery: fatigue model

The model-training code for Social Battery, split out of the team's app repo
([Group4_ProjectinProgramingandAI](https://github.com/annychen2006/Group4_ProjectinProgramingandAI)).
The Flask app, database schema and seed script stay in that repo.

## What's here

| Path | What it is |
|---|---|
| `data/interactions.csv` | One row per logged interaction (type, minutes, who, date) |
| `data/daily_fatigue.csv` | One row per person per day, with the outcome `fatigue_score` (1 = fully charged, 10 = drained) |
| `analysis/fatigue_model.py` | Group model v1: should the app tell this user to recharge? |
| `analysis/regressions.py` | Earlier exploration: every combination of covariates, ranked by R² |
| `model/fatigue_v1.py`, `model/nudge_rule.py` | The fitted model and decision rule as plain Python, copied into the app (no fitting code) |
| `model/INTEGRATION.md` | Instructions for adding those two files to the app |
| `analysis/check_model_files.py` | Checks the two model files against the statsmodels fit on every logged day |
| `analysis/*.md, *.csv, *.json, *.png` | Outputs written by the two scripts (plus `regression_report.md`, written by hand) |

The data is 8 person-days, self-logged by the four team members on 14–19 October 2026.

## Synthetic v2 experiment

`python -m analysis.fatigue_v2` trains a decision tree on the difference between
the existing fixed v1 regression prediction and `fatigue_score`. It uses the
v2 `daily_log.csv` user-days, including sleep, caffeine, exercise, stress,
downtime, screen time, and commute inputs. The v1 coefficients stay fixed.

The split is **70% training / 30% test** by complete simulated user: seven
users (294 days) for training and three users (126 days) for the untouched
test set. Tree depth and minimum leaf size are chosen by grouped cross
validation inside the training set. `analysis/v2/results.json` has the exact
split, settings, and held-out metrics; `analysis/v2/test_predictions.csv` has
the 126 test predictions. The fitted tree is saved as
`model/fatigue_v2_tree.json`; `model/fatigue_v2.py` evaluates it without a
scikit-learn dependency in the app. Call its `predict_fatigue(features)` with
the five v1 inputs plus `sleep_hours`, `caffeine_mg`, `exercise`,
`stress_1to5`, `downtime`, `high_screen_time`, and `long_commute`, then pass
the score to `model.nudge_rule.decide`.

The v2 data is **synthetic**, generated from known rules. These results show
performance on simulated unseen users, not real-world predictive validity.

### V2 as the app serves it

`python -m analysis.fatigue_v2_forest` replaced the tree with a random forest
on the same v1 error. That forest could give a longer day a lower estimate:
on 119 of the 126 held-out days, adding lecture time in 5-minute steps lowered
the estimate at some step.

`python -m analysis.fatigue_v2_monotone` fits the model the app serves now. A
regression is refit on the 294 training days with interaction slopes that
cannot be negative, and a forest corrects it using only the eight inputs that
are not about interactions. More interaction time or one more interaction
never lowers the estimate. On the same 126 held-out days the mean absolute
error is 1.23 (forest before: 1.49; v1: 3.44).
[`analysis/v2/monotone_report.md`](analysis/v2/monotone_report.md) has the
full comparison. The fitted model is `model/fatigue_v2_monotone.joblib`, read
by `model/fatigue_v2_monotone.py`; copy both, with `model/personality.py`,
into the app's `model/` folder.

`python -m analysis.personality_check` scores that model with and without the
introvert/extrovert adjustment in `model/personality.py`
([evidence](analysis/personality_evidence.md)).

## Group model v1

`analysis/fatigue_model.py` fits v1: M5 from the team spreadsheet, a linear
regression of `fatigue_score` on interaction count, social/academic/work shares
of the day and a weekend indicator. With fewer than 30 rows there is no 70/30
split, so v1 is fit on all 8 days, with leave-one-out as a check on new days.
It compares v1 with the baseline (the average fatigue, so the app never
nudges), reproduces the spreadsheet's M1–M5 for comparison, and values both
rules under assumed dollar figures. `should_nudge` returns the decision for a
new day. The dollar values and user count are assumptions, set at the top of
the script.

## Run

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python analysis/fatigue_model.py   # v1 report, results, data file and charts
python analysis/regressions.py     # all-subsets regressions
python analysis/check_model_files.py  # model/ files match the fit (8/8)
```

`fatigue_model.py` writes `analysis/fatigue_model_report.md` (every number),
`fatigue_model_results.json`, `fatigue_model_data.csv`, `fatigue_model_chart.png`
(predicted vs actual) and `fatigue_model_comparison.png` (all candidate models).
`regressions.py` writes `analysis/regression_results.csv` and `regression_ranking.csv`.
