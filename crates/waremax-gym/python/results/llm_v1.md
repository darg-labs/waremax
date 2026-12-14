### MixedFleetUrgent

Seeds 1000–1009 (n = 10). The agent makes the first 10 decisions (at most 25 model turns), then `auction` finishes the shift. Service level %, mean ± 95% CI; Δ are paired by seed, in points. Fastest = share of the agent's assignments with more than one candidate that went to the robot with the smallest minimum travel time.

| agent | service level % | Δ vs random prefix | Δ vs `auction` throughout | valid tool calls | fastest | turns / episode |
|---|---|---|---|---|---|---|
| random (scripted) | 92.0 ± 2.4 | – | +0.5 ± 3.7 | 100.0% (100/100) | 6% (6/100) | 10.0 |
| nearest (scripted) | 91.5 ± 3.8 | -0.5 ± 3.7 | +0.0 ± 0.0 | 100.0% (100/100) | 100% (100/100) | 10.0 |
| Qwen2.5-3B-Instruct (Q4_K_M) | 92.2 ± 3.3 | +0.2 ± 2.0 | +0.7 ± 3.8 | 99.2% (123/124) | 22% (22/100) | 12.4 |
| `auction` throughout | 91.5 ± 3.8 | -0.5 ± 3.7 | – | – | – | – |
| masked-random throughout | 81.5 ± 4.1 | -10.5 ± 2.9 | -10.0 ± 3.1 | – | – | – |

### MixedFleetTight

Seeds 1000–1009 (n = 10). The agent makes the first 10 decisions (at most 25 model turns), then `auction` finishes the shift. Service level %, mean ± 95% CI; Δ are paired by seed, in points. Fastest = share of the agent's assignments with more than one candidate that went to the robot with the smallest minimum travel time.

| agent | service level % | Δ vs random prefix | Δ vs `auction` throughout | valid tool calls | fastest | turns / episode |
|---|---|---|---|---|---|---|
| random (scripted) | 77.7 ± 7.4 | – | +2.6 ± 7.1 | 100.0% (100/100) | 6% (6/100) | 10.0 |
| nearest (scripted) | 75.1 ± 7.2 | -2.6 ± 7.1 | +0.0 ± 0.0 | 100.0% (100/100) | 100% (100/100) | 10.0 |
| Qwen2.5-3B-Instruct (Q4_K_M) | 72.0 ± 13.0 | -5.7 ± 11.9 | -3.2 ± 12.3 | 99.1% (115/116) | 19% (19/100) | 11.6 |
| `auction` throughout | 75.1 ± 7.2 | -2.6 ± 7.1 | – | – | – | – |
| masked-random throughout | 41.1 ± 5.4 | -36.6 ± 6.0 | -34.0 ± 8.5 | – | – | – |
