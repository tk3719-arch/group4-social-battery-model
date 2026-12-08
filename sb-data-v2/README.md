# Social Battery: synthetic dataset (v2)

**SYNTHETIC DATA.** Built by `generate_data.py` (fixed seed, reproducible). It extends our Oct 2026 pilot
logs (same two-table structure and interaction types) to 10 simulated users x 6 weeks (Oct 12 to Nov 22, 2026).
Effect directions come from the pilot regression (work drains most, weekends help) and sleep/stress research.
The week of Nov 9 is simulated as an exam week.

## interactions.csv (one row per interaction of 10+ minutes)
| Column | Meaning |
|---|---|
| interaction_id, user_id, date | ids and day |
| type | Friend, Family, Party / group hangout, Date, Lecture, Class discussion, Group Work, Study group, Teacher / office hours, Work meeting, Work shift, Networking / interview |
| category | social / academic / work |
| duration_min | minutes |

## daily_log.csv (one row per user per day: the modelling table)
| Column | Meaning |
|---|---|
| user_id | simulated user U01 to U10 |
| date, day_of_week, weekend | when |
| interaction_count | interactions that day |
| social_min, academic_min, work_min | minutes by category (summed from interactions.csv) |
| social_day_share, academic_day_share, work_day_share | minutes / 1440, as in the pilot model |
| sleep_hours | sleep the night before |
| caffeine_mg | total caffeine that day in mg (drinks converted: coffee ~95, espresso ~65, large coffee ~250, cold brew ~200, Red Bull ~80, Monster ~160, Celsius ~200, black tea ~45, matcha ~60, soda ~35) |
| high_caffeine | 1 = 400 mg or more (FDA's general daily limit for healthy adults) |
| exercise | 1 = 20+ minutes of deliberate exercise that raised heart rate (gym, run, cycling, class, sport, swim). Walking, commuting on foot and step counts do not count |
| stress_1to5 | background stress |
| downtime | 1 = had real alone/recharge time |
| high_screen_time | 1 = screen time above a 4-hour baseline |
| long_commute | 1 = commute over 30 minutes |
| **fatigue_score** | **regression outcome**: 1 = fully charged, 10 = drained |
| **fatigue_level** | **tree outcome (3 classes)**: low 1-3, medium 4-6, high 7-10 |
| **needs_recharge** | **tree outcome (yes/no)**: 1 if fatigue >= 7 |
