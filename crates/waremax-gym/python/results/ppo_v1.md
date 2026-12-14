| scenario | policy | service level % | Δ vs masked-random | p | Δ vs best heuristic | p |
|---|---|---|---|---|---|---|
| MixedFleetTight | PPO train seed 0 | 40.1 ± 7.1 | -2.1 ± 5.9 | 0.472 | -35.4 ± 6.0 | < 0.001 |
| MixedFleetTight | PPO train seed 1 | 71.6 ± 3.1 | +29.4 ± 3.9 | < 0.001 | -3.9 ± 2.8 | 0.009 |
| MixedFleetTight | PPO train seed 2 | 66.9 ± 4.3 | +24.7 ± 4.5 | < 0.001 | -8.6 ± 3.6 | < 0.001 |
| MixedFleetTight | PPO, mean of training seeds | 59.5 ± 3.9 | +17.3 ± 3.6 | < 0.001 | -15.9 ± 2.8 | < 0.001 |
| MixedFleetTight | best heuristic (auction) | 75.5 ± 3.7 | +33.3 ± 4.5 | < 0.001 | – | – |
| MixedFleetTight | masked-random | 42.2 ± 3.7 | – | – | -33.3 ± 4.5 | < 0.001 |
| MixedFleetTightPeak | PPO train seed 0 | 32.8 ± 7.8 | +14.2 ± 6.4 | < 0.001 | -16.9 ± 6.4 | < 0.001 |
| MixedFleetTightPeak | PPO train seed 1 | 33.9 ± 7.6 | +15.3 ± 6.7 | < 0.001 | -15.7 ± 6.3 | < 0.001 |
| MixedFleetTightPeak | PPO train seed 2 | 37.5 ± 7.5 | +18.9 ± 6.5 | < 0.001 | -12.1 ± 5.3 | < 0.001 |
| MixedFleetTightPeak | PPO, mean of training seeds | 34.7 ± 7.0 | +16.1 ± 5.8 | < 0.001 | -14.9 ± 5.2 | < 0.001 |
| MixedFleetTightPeak | best heuristic (auction) | 49.7 ± 8.3 | +31.1 ± 7.7 | < 0.001 | – | – |
| MixedFleetTightPeak | masked-random | 18.6 ± 5.0 | – | – | -31.1 ± 7.7 | < 0.001 |
