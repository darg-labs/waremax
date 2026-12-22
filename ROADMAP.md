# WareMax roadmap

This is the issue-backed plan for WareMax. Every line links to an open issue, and nothing goes on this page without one. The same issues are on the org-wide [Darg Labs roadmap board](https://github.com/orgs/darg-labs/projects/1), with their area, size and priority, and they are grouped here by the milestones [Now](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+milestone%3ANow), [Next](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+milestone%3ANext) and [Later](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+milestone%3ALater).

Want to help? Comment on an issue to claim it, and see [CONTRIBUTING.md](CONTRIBUTING.md). [Good first issues](https://github.com/darg-labs/waremax/issues?q=is%3Aopen+label%3A%22good+first+issue%22) are small and come with pointers.

## Now

Fix what is broken, back every number with a receipt, and make the benchmark easy to reach.

- Fix the LLM-agent interface on the v1 scenarios: OpenEnv `reset` rejects v1 names, and the MixedFleetUrgent briefing states the wrong due time ([#21](https://github.com/darg-labs/waremax/issues/21)).
- Commit receipts for the three claims that have none (C11, L7, R21), or withdraw them ([#44](https://github.com/darg-labs/waremax/issues/44)).
- Fill in the missing PPO rows for MixedFleetUrgent-v1 and the hard scenario MixedFleetTight30s-v1 ([#41](https://github.com/darg-labs/waremax/issues/41)).
- Check determinism across platforms with macOS and Windows CI and a golden trajectory test ([#23](https://github.com/darg-labs/waremax/issues/23)).
- Make `waremax benchmark --suite` load the suite file it is given instead of silently using the defaults ([#38](https://github.com/darg-labs/waremax/issues/38)).
- Bring the simulator feature checklist in [`docs/roadmap.md`](docs/roadmap.md) up to date with the code ([#39](https://github.com/darg-labs/waremax/issues/39)).
- List WareMax on the Gymnasium third-party environments page ([#27](https://github.com/darg-labs/waremax/issues/27)) and in Awesome Discrete Event Simulation ([#28](https://github.com/darg-labs/waremax/issues/28)).
- Fix the README's Simulator CLI examples, which the current CLI rejects, and test them in CI ([#56](https://github.com/darg-labs/waremax/issues/56)).
- Give the router unit tests ([#57](https://github.com/darg-labs/waremax/issues/57)), keep A* optimal on express lanes and short edges ([#58](https://github.com/darg-labs/waremax/issues/58)), and make route-cache eviction deterministic ([#65](https://github.com/darg-labs/waremax/issues/65)).
- Make the CLI safer and checked: `waremax ui` on loopback by default ([#59](https://github.com/darg-labs/waremax/issues/59)), `waremax sweep` rejecting bad values ([#60](https://github.com/darg-labs/waremax/issues/60)), and integration tests for the main subcommands ([#61](https://github.com/darg-labs/waremax/issues/61)).
- Let people watch and reuse the environment: a text render mode ([#62](https://github.com/darg-labs/waremax/issues/62)) and a runnable snapshot and rollout example ([#63](https://github.com/darg-labs/waremax/issues/63)).
- Reproduce the v1 heuristic baselines on another platform and commit the receipt ([#64](https://github.com/darg-labs/waremax/issues/64)).
- Clear the nine RustSec advisories in `Cargo.lock` (one a `lopdf` vulnerability) and check advisories in CI ([#76](https://github.com/darg-labs/waremax/issues/76)).

## Next

Close the gap between learned agents and the rollout reference, and widen the agent interfaces.

- Train a longer MaskablePPO on MixedFleetTight-v1, selecting checkpoints on selection seeds only ([#45](https://github.com/darg-labs/waremax/issues/45)).
- Distil the causal rollout reference into a fast learned dispatcher with behaviour cloning and DAgger ([#46](https://github.com/darg-labs/waremax/issues/46)).
- Add a deadline-aware dispatch heuristic, the missing strong baseline for the due-time-driven v1 scenarios ([#47](https://github.com/darg-labs/waremax/issues/47)).
- Make the causal rollout more conservative (a deviation margin, more samples) and measure the gain ([#48](https://github.com/darg-labs/waremax/issues/48)).
- Give the v0 PPO grid selection seeds, so its best configuration isn't picked on the benchmark seeds ([#49](https://github.com/darg-labs/waremax/issues/49)).
- Evaluate a larger open-weight LLM on Research-v0 and its held-out split ([#50](https://github.com/darg-labs/waremax/issues/50)).
- Extend the LLM operator baseline beyond the first 10 decisions of a shift ([#51](https://github.com/darg-labs/waremax/issues/51)).
- Publish prebuilt `waremax-gym` wheels so `pip install` works without a Rust toolchain ([#22](https://github.com/darg-labs/waremax/issues/22)).
- Run WareMax through verifiers ([#30](https://github.com/darg-labs/waremax/issues/30)) and Inspect AI ([#31](https://github.com/darg-labs/waremax/issues/31)).
- Add cargo-deny and pip-audit to CI ([#25](https://github.com/darg-labs/waremax/issues/25)).
- Convert Nav2 occupancy-grid maps into WareMax map graphs, so teams can run the benchmark on their own floor plans ([#67](https://github.com/darg-labs/waremax/issues/67)).
- Replay `waremax run --trace` output in Rerun or Foxglove ([#68](https://github.com/darg-labs/waremax/issues/68)).
- Measure how often same-round reassignment drops a decision, and whether fixing it changes the baselines ([#72](https://github.com/darg-labs/waremax/issues/72)).
- Benchmark a min-cost matching dispatcher, the classical batch-assignment baseline ([#73](https://github.com/darg-labs/waremax/issues/73)).

## Later

Harder evaluation: held-out settings, generated questions and learned research agents.

- Add held-out layout variants to the v1 benchmark's sealed split ([#52](https://github.com/darg-labs/waremax/issues/52)).
- Generate Research-v0 questions instead of drawing from a fixed menu of ten ([#53](https://github.com/darg-labs/waremax/issues/53)).
- Train a learned agent on Research-v0 and compare it with the scripted baselines ([#54](https://github.com/darg-labs/waremax/issues/54)).
- Study alternative confirmation rules for Research-v0 claims ([#55](https://github.com/darg-labs/waremax/issues/55)).
- Write a tutorial: "Does your RL agent beat a heuristic?" on the v1 scenarios ([#24](https://github.com/darg-labs/waremax/issues/24)).
- Add keywords, categories and the right links to the published crates' metadata ([#29](https://github.com/darg-labs/waremax/issues/29)).
- Bridge WareMax to Open-RMF, so dispatch results can be executed by simulated ROS 2 fleets ([#66](https://github.com/darg-labs/waremax/issues/66)).
- Add a per-robot multi-agent (PettingZoo) dispatching environment ([#69](https://github.com/darg-labs/waremax/issues/69)) and a batched native environment for faster training ([#70](https://github.com/darg-labs/waremax/issues/70)).
- Import public RMFS layouts as scenarios, as material for held-out splits ([#71](https://github.com/darg-labs/waremax/issues/71)).
- Check whether the heuristic ranking holds under other traffic models ([#74](https://github.com/darg-labs/waremax/issues/74)), and whether observation features saturate on larger layouts ([#75](https://github.com/darg-labs/waremax/issues/75)).

## Simulator feature plan

The original phased plan for the simulator itself (v0 to v3: flows, policies, traffic control, storage, distributed runs and replay) is kept in [`docs/roadmap.md`](docs/roadmap.md). Items from it move onto this page when someone opens an issue for them.
