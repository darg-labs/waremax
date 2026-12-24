# WareMax for Inspect AI (experimental)

An [Inspect AI](https://inspect.aisi.org.uk/) task: the model operates one
simulated warehouse shift per sample through WareMax's six operator tools
(`get_state`, `query_orders`, `assign_task`, `defer_task`, `advance_time`,
`finish`). The score is the simulator's end-of-shift **service level** in
[0, 1]. No judge model is involved. The scorer re-runs each episode from
`(scenario, seed, action_log)` with `waremax_gym.replay` and refuses to score
if the replay disagrees with the live run.

## Install and run

```bash
pip install ./crates/waremax-gym ./integrations/inspect   # Python 3.11+
inspect eval integrations/inspect/waremax_inspect.py --model <provider/model> \
    -T scenario=StandardTight -T seeds=1000-1029
inspect view                                               # browse the logs
```

Offline (no API key), with Inspect's mock model, which calls no tools, so every
decision is made by the default dispatcher:

```bash
inspect eval integrations/inspect/waremax_inspect.py --model mockllm/model -T scenario=Quick -T seeds=17
```

Task options (`-T name=value`):

| option | default | meaning |
|---|---|---|
| `scenario` | `StandardTight` | a scenario from `waremax_gym.SCENARIOS` |
| `seeds` | `1000-1029` | `"1000-1029"`, `"17"` or `"1,5,9"`; 1000–1029 are the held-out benchmark seeds of [`docs/baselines.md`](../../docs/baselines.md) |
| `max_tool_calls` | `200` | tool calls per sample; later calls are refused with a message. The sample's message limit is `2 × max_tool_calls + 4` |
| `default_policy` | `nearest_robot` | dispatcher for the decisions left when the model stops |

## Reading the scores

- `service_level` (mean, stderr): on-time completed orders ÷ (completed orders +
  orders still open past their deadline at the end of the shift). Same reward as
  the OpenEnv server and the TRL adapter.
- Each sample's score `metadata` has the full KPI set, the reference heuristic's
  service level on the same scenario and seed (`round_robin`), the difference
  (`service_level_vs_reference`), and how many decisions the model made itself
  (`decisions_by_agent`), deferred, and delegated to each built-in dispatcher.
  A model that delegates everything scores exactly like the dispatcher it chose;
  compare `decisions_by_agent` before reading a high score as the model's own.

## Tests

`tests/test_inspect_task.py` runs the task end to end with `mockllm/model` and
scripted tool calls (CI job `llm-integrations`): a scripted episode scores its
replay, an invalid robot id is rejected in the tool reply, a model that calls
no tools gets the default-policy result, two samples in one eval do not share
simulator state, and the tool-call budget is enforced. No real model has been
evaluated through this task yet.

```bash
pytest -q integrations/inspect/tests
```
