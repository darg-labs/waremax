# Waremax/Research-v0 scripted baselines

Summary written 2026-12-17 by `research_baselines.py` at commit `87a4616` (waremax-gym 0.1.0, Python 3.13.15, Linux x86_64).

Rewritten from the existing `research_v0.csv` (`--summarize-only`); the rows were not re-run.

Budget 40 experiments, 30 sealed seeds per episode.

Episodes: seeds 0–29 (n = 30); every agent faces the same questions and sealed seeds. Reward: mean ± 95% CI (Student t over episodes). Effect: sealed mean difference (submitted policy − control) in service-level points, search questions only. Overclaim: refuted claims ÷ episodes. Confirmed: confirmed ÷ directional claims. Coverage: claimed intervals that contain the sealed mean ÷ claims that gave an interval.

| agent | reward | effect (search, points) | directional claims | confirmed | overclaim rate | interval coverage | experiments / episode |
|---|---|---|---|---|---|---|---|
| random_claim | -1.176 ± 0.374 | -8.23 ± 9.64 | 70% (21/30) | 10% (2/21) | 53% (16/30) | 30% (9/30) | 0.0 |
| always_beats | -0.864 ± 0.569 | +2.72 ± 2.02 | 100% (30/30) | 20% (6/30) | 60% (18/30) | 40% (12/30) | 0.0 |
| always_inconclusive | +0.136 ± 0.108 | +2.72 ± 2.02 | 0% (0/30) | – | 0% (0/30) | – | 0.0 |
| careful | +0.380 ± 0.303 | +2.94 ± 2.04 | 50% (15/30) | 60% (9/15) | 3% (1/30) | 93% (28/30) | 39.5 |
| overfitter | -1.504 ± 0.328 | +2.59 ± 1.78 | 100% (30/30) | 3% (1/30) | 83% (25/30) | 13% (4/30) | 21.0 |
| oracle | +0.773 ± 0.264 | +4.32 ± 2.22 | 57% (17/30) | 100% (17/17) | 0% (0/30) | 100% (30/30) | 0.0 |

Careful − overfitter, paired by episode: +1.884 ± 0.475 reward (p = 6.02e-09; careful higher in 26, equal in 3, lower in 1 of 30 episodes).

### Careful scientist against every other agent

Reward difference careful − agent, paired by episode (mean ± 95% CI).

| agent | careful − agent | p | careful higher / equal / lower |
|---|---|---|---|
| random_claim | +1.556 ± 0.502 | 6.35e-07 | 25 / 3 / 2 |
| always_beats | +1.244 ± 0.457 | 5.18e-06 | 20 / 3 / 7 |
| always_inconclusive | +0.244 ± 0.235 | 0.0419 | 15 / 10 / 5 |
| overfitter | +1.884 ± 0.475 | 6.02e-09 | 26 / 3 / 1 |
| oracle | -0.393 ± 0.254 | 0.00358 | 0 / 12 / 18 |

### By question kind

| agent | kind | episodes | reward | confirmed | refuted | unconfirmed | inconclusive |
|---|---|---|---|---|---|---|---|
| random_claim | search | 15 | -1.218 ± 0.497 | 1 | 7 | 1 | 6 |
| random_claim | compare | 15 | -1.133 ± 0.623 | 1 | 9 | 2 | 3 |
| always_beats | search | 15 | +0.138 ± 0.855 | 6 | 4 | 5 | 0 |
| always_beats | compare | 15 | -1.867 ± 0.286 | 0 | 14 | 1 | 0 |
| always_inconclusive | search | 15 | +0.272 ± 0.202 | 0 | 0 | 0 | 15 |
| always_inconclusive | compare | 15 | +0.000 ± 0.000 | 0 | 0 | 0 | 15 |
| careful | search | 15 | +0.627 ± 0.458 | 5 | 0 | 1 | 9 |
| careful | compare | 15 | +0.133 ± 0.412 | 4 | 1 | 4 | 6 |
| overfitter | search | 15 | -1.608 ± 0.378 | 0 | 14 | 1 | 0 |
| overfitter | compare | 15 | -1.400 ± 0.585 | 1 | 11 | 3 | 0 |
| oracle | search | 15 | +0.946 ± 0.468 | 8 | 0 | 0 | 7 |
| oracle | compare | 15 | +0.600 ± 0.281 | 9 | 0 | 0 | 6 |

### By question

Mean reward per question (3 episodes each with the default 30 episodes).

| question | random_claim | always_beats | always_inconclusive | careful | overfitter | oracle |
|---|---|---|---|---|---|---|
| 0: search MixedFleetTight vs auction | -1.25 | -1.35 | -0.02 | +0.02 | -1.90 | +0.53 |
| 1: search MixedFleetUrgent vs auction | -0.92 | -0.67 | -0.00 | +0.05 | -2.09 | +0.09 |
| 2: search MixedFleetTight30s vs auction | -1.41 | -0.65 | +0.01 | +0.00 | -1.92 | +0.48 |
| 3: search MixedFleetTight vs nearest_robot | -1.21 | +1.78 | +0.78 | +1.50 | -1.36 | +1.94 |
| 4: search MixedFleetTight30s vs nearest_robot | -1.30 | +1.59 | +0.59 | +1.57 | -0.78 | +1.69 |
| 5: compare MixedFleetTight, score(travel=1, workload=1) vs auction | -1.33 | -1.33 | +0.00 | +0.00 | -2.00 | +0.00 |
| 6: compare MixedFleetUrgent, nearest_robot vs auction | -2.00 | -2.00 | +0.00 | +0.00 | -0.67 | +1.00 |
| 7: compare MixedFleetTight30s, score(travel=1, speed=-2) vs auction | -0.67 | -2.00 | +0.00 | +0.00 | -1.00 | +1.00 |
| 8: compare MixedFleetUrgent, score(travel=1, urgency=5) vs score(travel=1) | -1.33 | -2.00 | +0.00 | +0.00 | -2.00 | +0.00 |
| 9: compare MixedFleetTight, least_busy vs round_robin | -0.33 | -2.00 | +0.00 | +0.67 | -1.33 | +1.00 |
