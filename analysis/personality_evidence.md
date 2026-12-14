# Introversion, extroversion and social fatigue: what the research supports

Written 8 December 2026 to decide how the app should use a user's answer to "are you more introverted or extroverted?". The app's rule is in `model/personality.py`; the sums and the check against our data are in `analysis/personality_check.py` and `analysis/v2/personality_check.md`.

## Answer

- **Socialising tires everyone a few hours later.** Two diary studies found this, with no difference between introverts and extraverts.
- **Sustained socialising costs introverts more.** One randomised trial found that a week of acting extraverted raised tiredness for introverts and lowered it for extraverts. This is the only study found that measured the difference directly, on a "need to recharge" item.
- **The difference is small.** In that trial it is about 0.7 points on a 0–10 scale between an average person and someone one standard deviation more introverted, over a full day of socialising.
- **Our simulated data assumes an effect about five times larger.** `generate_data.py` makes simulated introverts 2.9 fatigue points more tired than simulated extroverts on average; the published effect at the same amount of social time is about 0.6 points.

So the app adds or removes **0.12 fatigue points per hour of social time** (introvert up, extrovert down, nothing for "in between"), capped at 8 hours, about one point at most.

## The studies

Numbers marked *full text* were read from the paper itself; *abstract* means only the abstract or a summary was available.

| Study | Design | Finding | Read |
|---|---|---|---|
| Jacques-Hamilton, Sun & Smillie (2019), *J. Exp. Psychol. Gen.* 148(9). [doi:10.1037/xge0000516](https://doi.org/10.1037/xge0000516) | Randomised trial, 147 adults (mean age 24, 70% women): act extraverted in your interactions for one week, or a sham task. Tiredness asked in the moment, 0–10: "How tired do you feel / how much do you feel the need to recharge right now?" | No effect on tiredness for the average participant. Trait extraversion changed that: condition × trait = −1.42 (SE 0.50, p < .01) per point of a 1–5 trait scale. People above +0.68 SD were less tired when acting extraverted; people below −1.39 SD were more tired. Introverts also gained less positive mood and felt less authentic. | full text |
| Leikas & Ilmarinen (2017), *J. Personality* 85(5). [doi:10.1111/jopy.12264](https://doi.org/10.1111/jopy.12264) | Diary study, 48 Finnish students (41 women), 5 reports a day for 12 days, 2,328 reports. Tiredness 1–7. | Sociable, talkative behaviour went with less tiredness in the moment and more tiredness 3 hours later (+0.08 per point of behaviour, SE 0.03). The number of people met explained 36% of that. Not different for introverts: each person's slope correlated .08 with trait extraversion (p = .60). Trait extraversion did not predict average tiredness. | full text |
| Leikas (2020), *Heliyon* 6(5), e04033. [doi:10.1016/j.heliyon.2020.e04033](https://doi.org/10.1016/j.heliyon.2020.e04033) | Replication: 74 students (58 women), 4 reports a day for 4 days, 1,046 reports. Tiredness 1–5. | Sociable behaviour predicted tiredness 2–3 hours later (+0.19, 95% CI .10 to .26). No detectable differences between people in that slope (p = .78). Trait extraversion did not predict average tiredness (.06, p = .60). | full text of methods and results |
| Margolis & Lyubomirsky (2020), *J. Exp. Psychol. Gen.* 149(4). [doi:10.1037/xge0000668](https://doi.org/10.1037/xge0000668) | 131 undergraduates acted extraverted for one week and introverted for another. | Well-being rose in the extraverted week and fell in the introverted week. Not different for introverts and extraverts. No tiredness measure. | full text |
| Zelenski, Santoro & Whelan (2012), *Emotion* 12(2). [doi:10.1037/a0025169](https://doi.org/10.1037/a0025169) | Short lab sessions of acting extraverted or introverted. | Introverts showed no emotional or cognitive cost from acting extraverted; extraverts acting introverted were slower on a later attention task. | abstract |
| Gallagher, Fleeson & Hoyle (2011), *Soc. Psychol. Personal. Sci.* 2(4). [doi:10.1177/1948550610390701](https://doi.org/10.1177/1948550610390701) | Lab study of acting against one's trait. | Extraverts found acting introverted effortful; introverts reported no extra effort acting extraverted. | abstract |
| Stephan, Sutin, Luchetti, Canada & Terracciano (2022), *Sci. Rep.* 12, 9156. [doi:10.1038/s41598-022-12707-2](https://doi.org/10.1038/s41598-022-12707-2) | Meta-analysis of seven cohorts, more than 40,000 adults, fatigue reported years apart. | Higher extraversion, openness, agreeableness and conscientiousness went with lower odds of fatigue (odds ratios 0.67–0.86 across those four traits). This is long-run fatigue in mostly older adults, not day-to-day social tiredness. | abstract |

## How the evidence was weighed

- The two diary studies say "no difference", but each had fewer than 75 people and their authors say they were too small to detect one.
- The trial is larger, randomised, and measured the exact thing this app is about. Its introvert result answered a preregistered exploratory question, not a hypothesis, and it has not been replicated.
- Short lab studies found no cost for introverts. They lasted minutes to hours, and the diary studies show tiredness arriving about 3 hours later.

The app therefore uses the trial's estimate as it stands, applies it only in proportion to social time, and caps it. It adds no fixed "introverts are more tired" amount, because both diary studies found none.

## From the trial to the app's number

| Step | Value |
|---|---|
| Condition × trait extraversion on tiredness (0–10), per trait point | −1.42 |
| One standard deviation of the trait, in trait points (from the paper's cut-offs: 3.79 is +0.68 SD, 2.72 is −1.39 SD) | 0.52 |
| Tiredness points per standard deviation | 0.73 |
| On the app's 1–10 scale (× 9/10) | 0.66 |
| Social hours a day in the trial (21 of every 60 minutes; 16 waking hours is our assumption) | 5.6 |
| **Fatigue points per social hour** | **0.12** |

"Introvert" and "extrovert" are treated as one standard deviation below and above average. "Social time" is the app's social category: friends, family, dates, parties and group hangouts.

## Limits

- One unreplicated trial sets the size. If it is wrong, the adjustment is wrong by the same proportion.
- The trial changed behaviour for a week; the app applies its result to single days.
- A three-way self-label is a coarse measure of the trait. The studies used 20- to 60-item questionnaires.
- Participants were mostly young and female, recruited through universities in Australia, Finland and the United States.
- Nothing here has been tested on our own users. The pilot logs have no personality column.

## Open data

- Jacques-Hamilton et al. share data and materials at https://osf.io/5xswa/. This is the dataset to re-estimate the effect from if the team wants its own number.
- The two Leikas papers do not link a public dataset.
- openESM is a catalogue of open experience-sampling datasets and is the place to look for more.
