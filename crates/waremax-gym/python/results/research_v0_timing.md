# Waremax/Research-v0: compute receipts

Machine: Intel Core i9-12950HX (24 threads), Linux x86_64, Python 3.13.15,
shared with other jobs (load average 40–50 during these runs), so wall
times are upper bounds. Code at commit `4dccdf8` (the research code is
unchanged at `526595d`, which the baseline summary names).

## Whole baseline run (`research_v0.csv`)

`/usr/bin/time -v env PYTHONPATH=crates/waremax-gym/python python crates/waremax-gym/python/research_baselines.py --episodes 30 --jobs 8`

```
User time (seconds): 2559.91
System time (seconds): 105.70
Elapsed (wall clock) time (h:mm:ss or m:ss): 10:00.31
```

30 episodes × 6 agents. The privileged oracle dominates: on a search
question it evaluates 23 grid members on 30 sealed seeds.

## One careful-scientist episode, fresh process (empty cache)

One process per episode, `time.process_time()` around
`ResearchSession(e)`, `agent_careful(s)` and `s.result()` (39–40
experiments plus the sealed verification of subject, reference and two
controls on 30 seeds):

```
episode 0 q0 search MixedFleetTight: careful wall 40.1s cpu 15.2s experiments 39 verdict inconclusive
episode 1 q1 search MixedFleetUrgent: careful wall 45.4s cpu 11.6s experiments 39 verdict inconclusive
episode 2 q2 search MixedFleetTight30s: careful wall 38.0s cpu 11.1s experiments 39 verdict inconclusive
episode 5 q5 compare MixedFleetTight: careful wall 41.7s cpu 16.7s experiments 40 verdict inconclusive
```
