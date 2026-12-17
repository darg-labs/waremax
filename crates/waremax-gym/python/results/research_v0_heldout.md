# Waremax/Research-v0 scripted baselines, held-out split

Summary written 2026-12-17 by `research_baselines.py` at commit `b606db3` (waremax-gym 0.1.0, Python 3.13.15, Linux x86_64).

Budget 40 experiments, 30 sealed seeds per episode.

Held-out split: claims are verified on the held-out variants (MixedFleetTight -> HeldoutTight, MixedFleetUrgent -> HeldoutUrgent, MixedFleetTight30s -> HeldoutTight30s) and held-out seeds (8000-8999); experiments are unchanged. The oracle reads the held-out seeds.

Episodes: seeds 0–29 (n = 30); every agent faces the same questions and sealed seeds. Reward: mean ± 95% CI (Student t over episodes). Effect: sealed mean difference (submitted policy − control) in service-level points, search questions only. Overclaim: refuted claims ÷ episodes. Confirmed: confirmed ÷ directional claims. Coverage: claimed intervals that contain the sealed mean ÷ claims that gave an interval.

| agent | reward | effect (search, points) | directional claims | confirmed | overclaim rate | interval coverage | experiments / episode |
|---|---|---|---|---|---|---|---|
| random_claim | -1.189 ± 0.378 | -8.14 ± 9.57 | 70% (21/30) | 10% (2/21) | 53% (16/30) | 23% (7/30) | 0.0 |
| always_beats | -0.525 ± 0.542 | +2.84 ± 2.02 | 100% (30/30) | 20% (6/30) | 43% (13/30) | 57% (17/30) | 0.0 |
| always_inconclusive | +0.142 ± 0.109 | +2.84 ± 2.02 | 0% (0/30) | – | 0% (0/30) | – | 0.0 |
| careful | +0.252 ± 0.334 | +3.08 ± 1.98 | 50% (15/30) | 47% (7/15) | 7% (2/30) | 83% (25/30) | 39.5 |
| overfitter | -1.422 ± 0.327 | +2.98 ± 2.16 | 100% (30/30) | 3% (1/30) | 80% (24/30) | 13% (4/30) | 21.0 |
| oracle | +0.778 ± 0.266 | +4.39 ± 2.12 | 57% (17/30) | 100% (17/17) | 0% (0/30) | 100% (30/30) | 0.0 |

Careful − overfitter, paired by episode: +1.674 ± 0.484 reward (p = 8.84e-08; careful higher in 24, equal in 5, lower in 1 of 30 episodes).

### Careful scientist against every other agent

Reward difference careful − agent, paired by episode (mean ± 95% CI).

| agent | careful − agent | p | careful higher / equal / lower |
|---|---|---|---|
| random_claim | +1.442 ± 0.560 | 1.21e-05 | 24 / 4 / 2 |
| always_beats | +0.777 ± 0.424 | 0.000789 | 15 / 9 / 6 |
| always_inconclusive | +0.110 ± 0.264 | 0.4 | 15 / 11 / 4 |
| overfitter | +1.674 ± 0.484 | 8.84e-08 | 24 / 5 / 1 |
| oracle | -0.525 ± 0.310 | 0.00165 | 0 / 11 / 19 |

### By question kind

| agent | kind | episodes | reward | confirmed | refuted | unconfirmed | inconclusive |
|---|---|---|---|---|---|---|---|
| random_claim | search | 15 | -1.245 ± 0.512 | 1 | 7 | 1 | 6 |
| random_claim | compare | 15 | -1.133 ± 0.623 | 1 | 9 | 2 | 3 |
| always_beats | search | 15 | +0.151 ± 0.850 | 6 | 4 | 5 | 0 |
| always_beats | compare | 15 | -1.200 ± 0.562 | 0 | 9 | 6 | 0 |
| always_inconclusive | search | 15 | +0.284 ± 0.202 | 0 | 0 | 0 | 15 |
| always_inconclusive | compare | 15 | +0.000 ± 0.000 | 0 | 0 | 0 | 15 |
| careful | search | 15 | +0.638 ± 0.445 | 5 | 0 | 1 | 9 |
| careful | compare | 15 | -0.133 ± 0.462 | 2 | 2 | 5 | 6 |
| overfitter | search | 15 | -1.710 ± 0.207 | 0 | 15 | 0 | 0 |
| overfitter | compare | 15 | -1.133 ± 0.623 | 1 | 9 | 5 | 0 |
| oracle | search | 15 | +1.022 ± 0.450 | 9 | 0 | 0 | 6 |
| oracle | compare | 15 | +0.533 ± 0.286 | 8 | 0 | 0 | 7 |

### By question

Mean reward per question (3 episodes each with the default 30 episodes).

| question | random_claim | always_beats | always_inconclusive | careful | overfitter | oracle |
|---|---|---|---|---|---|---|
| 0: search MixedFleetTight vs auction | -1.33 | +0.12 | +0.12 | +0.22 | -1.86 | +1.14 |
| 1: search MixedFleetUrgent vs auction | -1.08 | -1.34 | -0.00 | +0.03 | -2.05 | +0.07 |
| 2: search MixedFleetTight30s vs auction | -1.40 | -1.34 | -0.01 | +0.00 | -1.95 | +0.44 |
| 3: search MixedFleetTight vs nearest_robot | -1.02 | +1.92 | +0.92 | +1.88 | -1.07 | +1.95 |
| 4: search MixedFleetTight30s vs nearest_robot | -1.40 | +1.39 | +0.39 | +1.05 | -1.62 | +1.52 |
| 5: compare MixedFleetTight, score(travel=1, workload=1) vs auction | -1.33 | +0.00 | +0.00 | +0.00 | -1.33 | +0.00 |
| 6: compare MixedFleetUrgent, nearest_robot vs auction | -2.00 | -2.00 | +0.00 | +0.33 | +0.00 | +1.00 |
| 7: compare MixedFleetTight30s, score(travel=1, speed=-2) vs auction | -0.67 | -2.00 | +0.00 | -0.33 | -1.00 | +0.67 |
| 8: compare MixedFleetUrgent, score(travel=1, urgency=5) vs score(travel=1) | -1.33 | +0.00 | +0.00 | +0.00 | -1.33 | +0.00 |
| 9: compare MixedFleetTight, least_busy vs round_robin | -0.33 | -2.00 | +0.00 | -0.67 | -2.00 | +1.00 |
