# Local random forest experiment

The forest predicts the remaining error of the fixed v1 regression. It uses
the same 13 inputs and the same user-held-out 70/30 split as the single tree:
294 training days from seven users and 126 test days from U02, U06, and U09.
Twelve forest settings were compared by five-fold grouped cross validation
within the training users. The selected forest has 150 trees, uses 70% of
features at each split, and requires at least five samples per leaf.

| Held-out measure | V1 regression | V1 + single tree | V1 + forest |
|---|---:|---:|---:|
| Fatigue MAE | 3.44 | 1.97 | **1.49** |
| Fatigue RMSE | 4.07 | 2.54 | **1.88** |
| R² | -1.37 | 0.08 | **0.49** |
| Recharge accuracy | 50.0% | 72.2% | **79.4%** |
| Recharge precision | 37.6% | 53.5% | **65.0%** |
| Recharge recall | 100.0% | 60.5% | **68.4%** |
| False recharge alerts | 63 | 20 | **14** |
| Missed recharge days | **0** | 15 | 12 |

Forest confusion matrix at the 7-or-higher recharge threshold:

| Actual / predicted | No recharge | Recharge |
|---|---:|---:|
| No recharge | 74 | 14 |
| Recharge | 12 | 26 |

The forest improves this exploratory comparison with the single tree, but it
still misses 12 of 38 recharge days. The data is synthetic, and this test set
was already viewed during the single-tree experiment. These results should not
be treated as a fresh final estimate of real-user performance.

Run `python -m analysis.fatigue_v2_forest` to reproduce. The settings and exact
metrics are in `forest_results.json`, test rows in
`forest_test_predictions.csv`, and the fitted local model in
`model/fatigue_v2_forest.joblib`. Loading the joblib file requires scikit-learn
and should only be done with a trusted local file.
