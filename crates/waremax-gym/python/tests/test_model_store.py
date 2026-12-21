"""PPO model manifests (model_store.py, train_ppo_v1.py --save-dir / --eval-only).

The committed manifests in results/ppo_v1_models/ are checked without torch:
fields, digests, provenance, and that each manifest's evaluation summary is the
mean of its rows in the CSV it names. The round trip (train, save, reload,
re-evaluate) needs torch and sb3-contrib and is skipped without them (CI does
not install the training stack).
"""

from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from pathlib import Path

import pytest

PY = Path(__file__).resolve().parents[1]
RESULTS = PY / "results"
MANIFESTS = sorted((RESULTS / "ppo_v1_models").glob("*.json"))
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def test_manifests_are_committed():
    assert MANIFESTS, "results/ppo_v1_models/ has no manifests"


@pytest.mark.parametrize("path", MANIFESTS, ids=lambda p: p.stem)
def test_v1_manifest_fields_and_provenance(path):
    m = json.loads(path.read_text())
    assert m["name"] == path.stem
    assert m["model_file"] == f"{path.stem}.zip"
    assert HEX64.match(m["model_sha256"]) and HEX64.match(m["params_sha256"])
    assert m["model_bytes"] > 0
    assert m["reward_mode"] == "routed"
    assert m["env_id"] == f"Waremax/{m['scenario']}-v1"
    assert path.stem == f"{m['scenario']}_seed{m['train_seed']}"
    env = m["environment"]
    assert not env["git_commit"].endswith("-dirty"), "trained from an uncommitted tree"
    assert re.match(r"^[0-9a-f]{40}$", env["git_commit"])
    for key in ("python", "platform", "cpu_model", "logical_cpus", "ram_gb"):
        assert env[key], key
    for lib in ("torch", "stable_baselines3", "sb3_contrib", "gymnasium", "numpy"):
        assert env["versions"][lib], lib
    assert any(line.startswith("torch==") for line in env["pip_freeze"])
    assert env["torch_threads"] == 1
    assert not any("/home/" in line or "/Users/" in line for line in env["pip_freeze"])


@pytest.mark.parametrize("path", MANIFESTS, ids=lambda p: p.stem)
def test_v1_manifest_eval_summary_matches_its_rows(path):
    m = json.loads(path.read_text())
    with open(RESULTS / m["eval"]["rows_file"], newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["scenario"] == m["scenario"] and int(r["train_seed"]) == m["train_seed"]]
    lo, hi = m["eval"]["seeds"]
    assert sorted(int(r["eval_seed"]) for r in rows) == list(range(lo, hi + 1))
    assert all(int(r["timesteps"]) == m["timesteps"] for r in rows)
    mean = statistics.fmean(float(r["service_level_pct"]) for r in rows)
    assert mean == pytest.approx(m["eval"]["service_level_pct_mean"], abs=1e-6)


def test_save_and_eval_only_round_trip(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("sb3_contrib")
    sys.path.insert(0, str(PY))
    import train_ppo_v1 as t

    seeds = [1000]  # an evaluation seed; nothing is selected on it
    rows = t.train_and_eval("MixedFleetTight", 0, 256, seeds, tmp_path / "models",
                            tmp_path / "manifests", "rows.csv")
    t._write(tmp_path / "rows.csv", rows)
    manifest = tmp_path / "manifests" / "MixedFleetTight_seed0.json"
    again, mismatches = t.eval_only([manifest], tmp_path / "models", tmp_path / "rows.csv", seeds)
    assert mismatches == 0
    assert [r["service_level_pct"] for r in again] == [r["service_level_pct"] for r in rows]

    # A modified file is refused.
    with open(tmp_path / "models" / "MixedFleetTight_seed0.zip", "ab") as f:
        f.write(b"\0")
    with pytest.raises(ValueError, match="sha256"):
        t.eval_only([manifest], tmp_path / "models", None, seeds)
