"""Saving trained models with a provenance manifest, and loading them back.

``save_model`` writes ``<name>.zip`` (the sb3 model) into a model directory and
``<name>.json`` (the manifest) into a manifest directory. The manifest records
what was trained (scenario, reward mode, training seed, timesteps, ...), two
SHA256 digests, and the software and hardware it was trained on:

- ``model_sha256``: the SHA256 of the ``.zip`` file. sb3 writes zip entries
  with the current time, so two saves of the same weights differ here; this
  digest identifies *the file*.
- ``params_sha256``: the SHA256 of the policy parameters (every tensor of the
  policy ``state_dict``, in key order, as little-endian float32 bytes). It
  does not depend on when or where the file was written, so a re-trained model
  with identical weights has the same value; this digest identifies *the
  weights*.

``load_model`` refuses a file whose SHA256 does not match its manifest. Model
files stay out of git; the manifests are committed under ``results/``.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

MANIFEST_VERSION = 1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def params_sha256(model) -> str:
    """SHA256 over the policy's state_dict (keys and float32 little-endian values)."""
    import numpy as np

    h = hashlib.sha256()
    for key, tensor in model.policy.state_dict().items():
        h.update(key.encode())
        arr = tensor.detach().cpu().numpy()
        h.update(str(arr.shape).encode())
        h.update(np.ascontiguousarray(arr, dtype="<f4").tobytes())
    return h.hexdigest()


def _cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _ram_gb() -> float | None:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    return None


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).parent)
        commit = out.stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, cwd=Path(__file__).parent)
        return commit + ("-dirty" if dirty.stdout.strip() else "") if commit else "unknown"
    except OSError:
        return "unknown"


def _pip_freeze() -> list[str]:
    try:
        out = subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"],
                             capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip():
            # A local install ("name @ file:///path/...") would leak a machine path.
            lines = [line.split(" @ file:", 1)[0] + " @ <local path>" if " @ file:" in line
                     else line for line in out.stdout.splitlines() if line]
            return sorted(lines, key=str.lower)
    except OSError:
        pass
    # No pip in the environment (for example a uv venv): list installed distributions.
    from importlib import metadata
    return sorted({f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()},
                  key=str.lower)


def environment() -> dict:
    """Software and hardware of this process, for a manifest."""
    versions = {}
    for mod in ("waremax_gym", "numpy", "gymnasium", "torch", "stable_baselines3", "sb3_contrib"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001  (not installed, or no __version__)
            versions[mod] = None
    try:
        import torch
        torch_threads = torch.get_num_threads()
    except Exception:  # noqa: BLE001
        torch_threads = None
    try:
        load = os.getloadavg()
    except OSError:
        load = None
    return {
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "load_average": [round(x, 1) for x in load] if load else None,
        "torch_threads": torch_threads,
        "versions": versions,
        "pip_freeze": _pip_freeze(),
    }


def save_model(model, model_dir: Path, manifest_dir: Path, name: str, meta: dict) -> dict:
    """Save ``model`` as ``model_dir/name.zip`` and its manifest as ``manifest_dir/name.json``."""
    model_dir, manifest_dir = Path(model_dir), Path(manifest_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"{name}.zip"
    model.save(path)
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "name": name,
        **meta,
        "model_file": path.name,
        "model_bytes": path.stat().st_size,
        "model_sha256": sha256_file(path),
        "params_sha256": params_sha256(model),
        "saved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": environment(),
    }
    (manifest_dir / f"{name}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_manifest(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def load_model(manifest_path: Path, model_dir: Path, env=None):
    """Load the model a manifest describes from ``model_dir``, checking both digests."""
    from sb3_contrib import MaskablePPO

    manifest = load_manifest(manifest_path)
    path = Path(model_dir) / manifest["model_file"]
    got = sha256_file(path)
    if got != manifest["model_sha256"]:
        raise ValueError(f"{path}: sha256 {got} does not match the manifest "
                         f"({manifest['model_sha256']})")
    model = MaskablePPO.load(path, env=env, device="cpu")
    got = params_sha256(model)
    if got != manifest["params_sha256"]:
        raise ValueError(f"{path}: params_sha256 {got} does not match the manifest "
                         f"({manifest['params_sha256']})")
    return model, manifest
