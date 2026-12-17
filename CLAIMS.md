# Claim ledger

Every row is a number stated in the README or `docs/`, with the file that
proves it, the command that produced it, the commit and the hardware.

**Scope.** This ledger currently covers the `Waremax/Research-v0` numbers
(README section "Research-v0" and [`docs/research-env.md`](docs/research-env.md)).
The earlier numbers in the README and `docs/` (v0/v1 baselines, headroom
sweep, PPO, LLM floor) link to their result files in place but have no rows
here yet; see "What doesn't work yet" in the README.

Format: claim → evidence file → command → commit → hardware. Codes used in
the table:

- **Evidence E1:** [`research_v0.csv`](crates/waremax-gym/python/results/research_v0.csv)
  (one row per agent and episode) and its summary
  [`research_v0.md`](crates/waremax-gym/python/results/research_v0.md).
- **Command K2:** the per-episode timing snippet recorded in
  [`research_v0_timing.md`](crates/waremax-gym/python/results/research_v0_timing.md)
  (one process per episode, `time.process_time()`).
- **Command K3:** `python -m pytest -q crates/waremax-gym/python/tests/test_research.py`.
- **Command K1:** `PYTHONPATH=crates/waremax-gym/python python crates/waremax-gym/python/research_baselines.py --episodes 30 --jobs 8`
  (the summary was then rewritten from the CSV with `--summarize-only`).
- **Commit G1:** rows produced by the code at `4dccdf8`; CSV committed in
  `db72625`; summary rewritten at `87a4616` (committed in `cc69ce1`). The
  research code is identical across these commits.
- **Hardware H1:** Intel Core i9-12950HX (24 threads), Linux x86_64, Python
  3.13.15, 8 worker processes, shared machine (load average 40–50 from other
  jobs). The rewards do not depend on hardware load or `--jobs`.
- **Hardware H2:** GitHub Actions `ubuntu-latest` (CI) and H1.

| # | claim | where stated | evidence | command | commit | hardware |
|---|---|---|---|---|---|---|
| R1 | Careful scientist reward +0.380 ± 0.303 (30 episodes) | README; research-env.md | E1: summary table | K1 | G1 | H1 |
| R2 | Overfitter reward −1.504 ± 0.328 | README; research-env.md | E1: summary table | K1 | G1 | H1 |
| R3 | Always-inconclusive +0.136 ± 0.108; always-claims-beats −0.864 ± 0.569; random-claim −1.176 ± 0.374 | README; research-env.md | E1: summary table | K1 | G1 | H1 |
| R4 | Oracle (privileged) +0.773 ± 0.264; 17/17 directional claims confirmed | README; research-env.md | E1: summary table | K1 | G1 | H1 |
| R5 | Overclaim rates: careful 3% (1/30), overfitter 83% (25/30), always-beats 60% (18/30), random 53% (16/30), always-inconclusive and oracle 0% | README; research-env.md | E1: summary table | K1 | G1 | H1 |
| R6 | Careful − overfitter +1.884 ± 0.475 reward, paired by episode, p < 0.001, higher in 26, equal in 3, lower in 1 | README; research-env.md | E1: summary, both paired lines | K1 | G1 | H1 |
| R7 | Careful − always-inconclusive +0.244 ± 0.235 (p = 0.04; 15/10/5); careful − always-beats +1.244 ± 0.457 | research-env.md | E1: summary, "Careful scientist against every other agent" | K1 | G1 | H1 |
| R8 | Sealed effect on search episodes: careful +2.94 ± 2.04, overfitter +2.59 ± 1.78, always-beats and always-inconclusive +2.72 ± 2.02, random −8.23 ± 9.64, oracle +4.32 ± 2.22 points | research-env.md | E1: summary table | K1 | G1 | H1 |
| R9 | Directional claims, confirmed share and interval coverage per agent (e.g. careful 50%, 60% (9/15), 93% (28/30)); experiments per episode 39.5 (careful), 21.0 (overfitter) | research-env.md | E1: summary table | K1 | G1 | H1 |
| R10 | 5 of the careful scientist's 15 directional claims were unconfirmed | README ("a third"); research-env.md | E1: summary, "By question kind" (1 search + 4 compare) | K1 | G1 | H1 |
| R11 | The careful scientist's one overclaim: episode 17, question 7, claimed bound −4.58, sealed mean −2.99 | research-env.md | E1: CSV row `careful`, episode 17 | K1 | G1 | H1 |
| R12 | On questions 0–2 the careful scientist never claimed a gain over `auction` (9 episodes); the oracle confirmed one in 2 of 9 (+3.27 on MixedFleetTight, episode 10; +2.87 on MixedFleetTight30s, episode 22) | research-env.md | E1: CSV rows for questions 0–2 | K1 | G1 | H1 |
| R13 | Sealed 95% half-width 0.7–5.0 points in the careful scientist's episodes where subject and reference differ; 0 in the 6 where it submitted the control | research-env.md | E1: CSV rows `careful` (`sealed_ci_low`, `sealed_ci_high`, `subject`) | K1 | G1 | H1 |
| R14 | One careful-scientist episode costs 11–17 CPU seconds (about 40 s wall on the loaded machine) | README; research-env.md | `research_v0_timing.md` | K2 | `4dccdf8` | H1, one process |
| R15 | The whole baseline run: 2,666 CPU seconds, 10 minutes wall with 8 workers | research-env.md | `research_v0_timing.md` (`/usr/bin/time -v`) | K1 | G1 | H1 |
| R16 | Candidate queue length is 0 at every decision of the research scenarios | research-env.md | `test_candidate_queue_length_is_always_zero` in `test_research.py` | K3 | `87a4616` | H2 |

Design constants (budget 40, 30 sealed seeds, seed ranges 2000–2999 and
7000–7999, bonus +1, penalty −2, effect scale 10 points, the ten questions,
the 23-policy reference grid) are definitions, not measurements; they are
in [`research.py`](crates/waremax-gym/python/waremax_gym/research.py) and
[`research_baselines.py`](crates/waremax-gym/python/research_baselines.py),
and [`test_research.py`](crates/waremax-gym/python/tests/test_research.py)
checks the reward table and the seed split.
