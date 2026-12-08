# V2 fatigue model: held-out result

The fixed v1 regression supplies a fatigue prediction. A decision tree then
predicts the remaining error from the day's interactions and lifestyle inputs.
The corrected prediction is limited to the valid 1–10 scale. Both models use
the same 7-or-higher rule for a recharge nudge.

## 70/30 split

The 420 synthetic user-days were split by complete user, with random seed 42.
Seven users (294 days, 70%) were used for fitting and five-fold grouped model
selection. Three users (126 days, 30%) were held out for the final test. The
test users were U02, U06, and U09. The chosen tree has depth 5 and a minimum
of 5 training samples per leaf.

## Test results on 126 unseen-user days

| Measure | Existing v1 regression | V1 plus tree |
|---|---:|---:|
| Mean absolute error (fatigue points) | 3.44 | 1.97 |
| Root mean squared error | 4.07 | 2.54 |
| R² | -1.37 | 0.08 |
| Recharge decision accuracy | 50.0% | 72.2% |
| Recharge precision | 37.6% | 53.5% |
| Recharge recall | 100.0% | 60.5% |
| False recharge alerts | 63 | 20 |
| Missed recharge days | 0 | 15 |

The tree improved average score error and reduced false alerts, while missing
more recharge days. This tradeoff matters if missed recharge nudges are costly.
The data is generated from explicit simulation rules, so these numbers do not
establish performance on real user data. The split has only three test users;
results may shift with a different group of people.

Run `python -m analysis.fatigue_v2` to reproduce the split, tuning, fitted tree,
and exact metrics in `results.json`. Run `python -m analysis.check_v2` to confirm
that both workbook sheets match the CSVs and that the portable model reproduces
all 126 held-out predictions.
