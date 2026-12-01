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
