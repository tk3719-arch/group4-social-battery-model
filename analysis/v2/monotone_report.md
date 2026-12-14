# V2 where more interaction time never lowers fatigue

`python -m analysis.fatigue_v2_monotone` reproduces every number here.

## The problem

The forest served before corrects the v1 regression, mostly from v1's own number. v1 has no ceiling, so the correction grows as the day gets longer, and a forest can only change in steps. Where a step is larger than what the extra minutes add, a longer day gets a lower estimate.

Each of the 126 held-out days was lengthened in 5-minute steps up to 240 extra minutes of one interaction type:

| Time added to | Model | Days where the estimate fell at some step | Largest fall (fatigue points) |
|---|---|---:|---:|
| Friend | V1 + forest (served before) | 120 of 126 | 2.83 |
| Friend | New regression + lifestyle forest | 0 of 126 | 0.00 |
| Lecture | V1 + forest (served before) | 119 of 126 | 2.14 |
| Lecture | New regression + lifestyle forest | 0 of 126 | 0.00 |
| Work shift | V1 + forest (served before) | 120 of 126 | 6.20 |
| Work shift | New regression + lifestyle forest | 0 of 126 | 0.00 |

## The change

1. The regression is refit on the 294 synthetic training days. The slopes for interaction count and the academic and work shares may not go below zero; the social slope may not go below 0.12 fatigue points per hour, the size of the personality rule, so an extrovert's discount cannot outweigh it.
2. The forest corrects that regression and sees only the eight inputs that are not about interactions, so it cannot undo the interaction effect.

| Input | Fitted effect on fatigue |
|---|---:|
| One more interaction | +0.16 |
| One more social hour | +0.22 |
| One more academic hour | +0.26 |
| One more work hour | +0.44 |

None of the four limits was reached: the fitted slopes are above them.

The forest has 150 trees, at least 10 days per leaf, depth 3, and uses 100% of its inputs at each split. It was chosen from 24 settings by five-fold cross validation grouped by user inside the training users (MAE 1.15; on the same folds the regression alone gets 1.20 and the forest served before 1.50).

## Same 126 held-out days (users U02, U06 and U09)

| Held-out measure | V1 regression | V1 + single tree | V1 + forest (served before) | New regression alone | **New regression + lifestyle forest** |
|---|---:|---:|---:|---:|---:|
| Fatigue MAE | 3.44 | 1.97 | 1.49 | 1.30 | 1.23 |
| Fatigue RMSE | 4.07 | 2.54 | 1.88 | 1.59 | 1.54 |
| R² | -1.37 | 0.08 | 0.49 | 0.64 | 0.66 |
| Recharge accuracy | 50.0% | 72.2% | 79.4% | 81.7% | 81.0% |
| Recharge precision | 37.6% | 53.5% | 65.0% | 67.4% | 65.9% |
| Recharge recall | 100.0% | 60.5% | 68.4% | 76.3% | 76.3% |
| False recharge alerts | 63 | 20 | 14 | 14 | 15 |
| Missed recharge days | 0 | 15 | 12 | 9 | 9 |

The data is synthetic, and these test days were already viewed in the tree and forest experiments, so this is not a fresh estimate of how the model does on real users.

Exact numbers are in `monotone_results.json`, test rows in `monotone_test_predictions.csv`, and the fitted model in `model/fatigue_v2_monotone.joblib` (load it only from a trusted local file).
