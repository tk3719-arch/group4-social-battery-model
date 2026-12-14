# Personality adjustment: check

`python -m analysis.personality_check` reproduces every number here. The evidence behind the adjustment is in [`analysis/personality_evidence.md`](../personality_evidence.md).

## From the published trial to 0.12 points per social hour

| Step | Value |
|---|---|
| Condition x trait extraversion on momentary tiredness (0-10), per trait point (1-5 scale) | -1.42 |
| One standard deviation of trait extraversion, in trait points | 0.52 |
| Tiredness points (0-10) per standard deviation | 0.73 |
| On this app's 1-10 scale (x 9/10) | 0.66 |
| Social hours per day in the trial (21.02 of every 60 minutes x 16 waking hours, ASSUMED) | 5.6 |
| **Fatigue points per social hour, per standard deviation** | **0.12** |

## The simulation's personality effect is much larger than the published one

`generate_data.py` gives every simulated user a personality and uses it to build fatigue, but drops it from the CSVs, so no model trained on them can see it.

| Personality | Simulated users | Days | Mean fatigue | Social hours a day | Days at 7+ |
|---|---|---|---|---|---|
| ambivert | 3 | 126 | 5.62 | 2.34 | 36% |
| extrovert | 2 | 84 | 3.73 | 2.60 | 6% |
| introvert | 5 | 210 | 6.65 | 2.15 | 55% |

Simulated introverts average 2.9 fatigue points above simulated extroverts. The published effect, at the simulation's typical 2.3 social hours a day, is 0.6 points. The simulated gap is an assumption the team wrote into the generator, not a finding.

## V2 with and without the adjustment, same 126 held-out days

V2 here is the model the app serves: the regression plus lifestyle forest in [`monotone_report.md`](monotone_report.md).

| Test days | Model | Mean abs. error | RMSE | Nudge accuracy | Tired days caught | False alarms | Missed |
|---|---|---|---|---|---|---|---|
| All three users | V2 | 1.23 | 1.54 | 81.0% | 29 of 38 | 15 | 9 |
| All three users | V2 + personality | 1.09 | 1.38 | 84.1% | 29 of 38 | 11 | 9 |
| U02 (extrovert) | V2 | 1.65 | 1.93 | 73.8% | 2 of 2 | 11 | 0 |
| U02 (extrovert) | V2 + personality | 1.37 | 1.67 | 83.3% | 2 of 2 | 7 | 0 |
| U06 (introvert) | V2 | 1.12 | 1.39 | 78.6% | 14 of 23 | 0 | 9 |
| U06 (introvert) | V2 + personality | 0.98 | 1.23 | 78.6% | 14 of 23 | 0 | 9 |
| U09 (ambivert) | V2 | 0.92 | 1.20 | 90.5% | 13 of 13 | 4 | 0 |
| U09 (ambivert) | V2 + personality | 0.92 | 1.20 | 90.5% | 13 of 13 | 4 | 0 |

The test set has one simulated user of each personality, so this shows direction only. These days were already used to compare the earlier models, and the data is synthetic.
