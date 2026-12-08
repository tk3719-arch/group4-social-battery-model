"""Social Battery: SYNTHETIC dataset, extending our Oct 2026 pilot logs.
Same structure as the pilot (an interactions table + a daily fatigue table) with more people,
more days and more variables. Fixed seed, so every run gives the same files.

Outputs
  interactions.csv  one row per logged interaction (10+ minutes)
  daily_log.csv     one row per person per day: interaction totals + lifestyle variables + fatigue
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
N_USERS, START, N_DAYS = 10, "2026-10-12", 42          # 10 simulated users x 6 weeks = 420 days
SCREEN_BASELINE_H, COMMUTE_THRESHOLD_MIN = 4.0, 30

# interaction types from the pilot log -> category used in the model
TYPES = {
    "Friend": "social", "Family": "social", "Party / group hangout": "social", "Date": "social",
    "Lecture": "academic", "Class discussion": "academic", "Group Work": "academic",
    "Study group": "academic", "Teacher / office hours": "academic",
    "Work meeting": "work", "Work shift": "work", "Networking / interview": "work",
}
TYPE_MIN = {  # typical minutes (lognormal median)
    "Friend": 30, "Family": 50, "Party / group hangout": 150, "Date": 120,
    "Lecture": 90, "Class discussion": 20, "Group Work": 60, "Study group": 90,
    "Teacher / office hours": 15, "Work meeting": 40, "Work shift": 240, "Networking / interview": 45,
}
GROUP = {"Friend": (2, 3), "Family": (2, 5), "Party / group hangout": (5, 20), "Date": (2, 2),
         "Lecture": (20, 80), "Class discussion": (3, 25), "Group Work": (3, 5), "Study group": (3, 6),
         "Teacher / office hours": (2, 2), "Work meeting": (3, 10), "Work shift": (3, 15),
         "Networking / interview": (2, 4)}

users = []
for u in range(1, N_USERS + 1):
    users.append({
        "user_id": f"U{u:02d}",
        "personality": rng.choice(["Introvert", "Ambivert", "Extrovert"], p=[.35, .35, .30]),
        "has_job": int(rng.uniform() < 0.5),
        "base_sleep": rng.normal(7.0, 0.6),
        "base_commute": int(rng.choice([10, 20, 35, 50, 70])),
        "base_caffeine": rng.uniform(0.5, 3),
    })
DRAIN = {"Introvert": 1.5, "Ambivert": 1.0, "Extrovert": 0.6}   # how hard interactions hit
SOCIAL_LIFT = {"Introvert": 0.0, "Ambivert": -0.2, "Extrovert": -0.5}  # chosen socializing recharges extroverts

inter_rows, day_rows, iid = [], [], 1
for u in users:
    prev_fatigue = 5
    for d in pd.date_range(START, periods=N_DAYS):
        dow, weekend = d.day_name(), int(d.dayofweek >= 5)
        exam_week = int(d >= pd.Timestamp("2026-11-09") and d <= pd.Timestamp("2026-11-13"))

        # ---- interactions for the day
        if weekend:
            weights = {"Friend": 4, "Family": 3, "Party / group hangout": 2, "Date": 1,
                       "Study group": 1, "Work shift": 2 * u["has_job"]}
            n = rng.poisson(4)
        else:
            weights = {"Friend": 3, "Family": 1, "Lecture": 3, "Class discussion": 3, "Group Work": 2,
                       "Study group": 1 + 2 * exam_week, "Teacher / office hours": 1,
                       "Work meeting": 2 * u["has_job"], "Work shift": 1 * u["has_job"],
                       "Networking / interview": 0.5, "Party / group hangout": 0.3 + 0.7 * (dow == "Friday")}
            n = rng.poisson(6)
        names = [k for k, w in weights.items() if w > 0]
        probs = np.array([weights[k] for k in names], float); probs /= probs.sum()
        mins = {"social": 0, "academic": 0, "work": 0}
        felt_sum, big_groups = 0, 0
        for _ in range(n):
            t = rng.choice(names, p=probs)
            dur = int(max(10, round(rng.lognormal(np.log(TYPE_MIN[t]), 0.45) / 5) * 5))
            lo, hi = GROUP[t]; size = int(rng.integers(lo, hi + 1))
            cat = TYPES[t]
            base_felt = {"social": 3.6, "academic": 2.8, "work": 2.5}[cat]
            felt = base_felt - 0.4 * (DRAIN[u["personality"]] - 1) * (size > 6) - 0.002 * dur * DRAIN[u["personality"]]
            felt = int(np.clip(round(felt + rng.normal(0, 0.8)), 1, 5))
            mins[cat] += dur; felt_sum += felt; big_groups += int(size > 6)
            inter_rows.append({"interaction_id": iid, "user_id": u["user_id"], "date": d.date(),
                               "type": t, "category": cat, "duration_min": dur, "group_size": size,
                               "in_person": int(rng.uniform() < 0.85), "felt_1to5": felt})
            iid += 1

        # ---- lifestyle variables
        sleep = float(np.clip(rng.normal(u["base_sleep"] + 0.7 * weekend - 0.8 * exam_week, 0.9), 3.5, 10.5))
        caffeine = int(np.clip(rng.poisson(max(0.1, u["base_caffeine"] + 0.4 * (7 - sleep) + 0.8 * exam_week)), 0, 7))
        CAF = {"coffee": 95, "large coffee": 250, "espresso": 65, "cold brew": 200, "Red Bull": 80,
               "Monster": 160, "Celsius": 200, "black tea": 45, "matcha": 60, "soda": 35}
        drinks = rng.choice(list(CAF), size=caffeine, p=[.22, .10, .10, .08, .08, .08, .10, .10, .07, .07])
        caffeine_mg = int(sum(CAF[x] for x in drinks))
        exercise = int(rng.uniform() < 0.35)
        stress = int(np.clip(round(rng.normal(2.4 + 0.7 * (1 - weekend) + 1.3 * exam_week, 0.9)), 1, 5))
        downtime = int(rng.uniform() < (0.65 if weekend else 0.35))
        screen = float(max(0.5, rng.normal(4.2 + 0.6 * weekend - 0.4 * exercise, 1.4)))
        commute = 0 if (weekend and rng.uniform() < 0.6) else int(max(0, rng.normal(u["base_commute"], 10)))
        n_int = n
        avg_felt = round(felt_sum / n, 2) if n else None

        # ---- fatigue (1 = fully charged, 10 = drained); nonlinear pieces so trees have something to find
        dr = DRAIN[u["personality"]]
        f = (0.6
             + dr * (0.0045 * mins["social"] * (1 + SOCIAL_LIFT[u["personality"]]))
             + 0.006 * dr * mins["academic"]
             + 0.009 * mins["work"]
             + 0.05 * n_int * dr
             + 0.2 * big_groups * dr
             - 0.25 * ((avg_felt or 3) - 3)
             + (1.6 if sleep < 6 else 0) - 0.35 * (sleep - 7)
             + 0.45 * stress
             + 0.0012 * caffeine_mg + (0.8 if caffeine_mg >= 400 else 0)
             - 0.6 * exercise
             - 0.9 * downtime
             + 0.6 * int(screen > SCREEN_BASELINE_H)
             + 0.7 * int(commute > COMMUTE_THRESHOLD_MIN)
             - 0.9 * weekend + 0.4 * (dow == "Monday") + 0.3 * (dow == "Friday")
             + 0.15 * (prev_fatigue - 5)                        # carry-over from yesterday
             + rng.normal(0, 0.7))
        fatigue = int(np.clip(round(f), 1, 10))
        prev_fatigue = fatigue
        tot = sum(mins.values())
        day_rows.append({
            "user_id": u["user_id"], "personality": u["personality"], "has_job": u["has_job"],
            "date": d.date(), "day_of_week": dow, "weekend": weekend, "exam_week": exam_week,
            "interaction_count": n_int, "big_group_count": big_groups,
            "social_min": mins["social"], "academic_min": mins["academic"], "work_min": mins["work"],
            "total_interaction_min": tot,
            "social_day_share": round(mins["social"] / 1440, 4),
            "academic_day_share": round(mins["academic"] / 1440, 4),
            "work_day_share": round(mins["work"] / 1440, 4),
            "avg_felt_1to5": avg_felt,
            "sleep_hours": round(sleep, 1), "caffeine_mg": caffeine_mg, "high_caffeine": int(caffeine_mg >= 400), "exercise": exercise,
            "stress_1to5": stress, "downtime": downtime,
            "screen_time_hours": round(screen, 1), "high_screen_time": int(screen > SCREEN_BASELINE_H),
            "commute_min": commute, "long_commute": int(commute > COMMUTE_THRESHOLD_MIN),
            "fatigue_score": fatigue,
            "fatigue_level": "low" if fatigue <= 3 else ("medium" if fatigue <= 6 else "high"),
            "needs_recharge": int(fatigue >= 7),
        })

inter = pd.DataFrame(inter_rows)[["interaction_id", "user_id", "date", "type", "category", "duration_min"]]
inter.to_csv("interactions.csv", index=False)
# keep only the variables the team agreed on: thresholds are yes/no, exact screen/commute values are dropped
KEEP = ["user_id", "date", "day_of_week", "weekend",
        "interaction_count", "social_min", "academic_min", "work_min",
        "social_day_share", "academic_day_share", "work_day_share",
        "sleep_hours", "caffeine_mg", "high_caffeine", "exercise", "stress_1to5", "downtime",
        "high_screen_time", "long_commute",
        "fatigue_score", "fatigue_level", "needs_recharge"]
daily = pd.DataFrame(day_rows)[KEEP]
daily.to_csv("daily_log.csv", index=False)
print(len(inter_rows), "interactions,", len(daily), "daily rows")
print("fatigue distribution:", daily.fatigue_score.value_counts().sort_index().to_dict())
print("needs_recharge rate:", round(daily.needs_recharge.mean(), 2))
