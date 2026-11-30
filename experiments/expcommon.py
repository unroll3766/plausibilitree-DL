"""Shared helpers for the experiments/ harness (not production code).

The harness drives the notebooks in notebooks/ by exec'ing their code cells
with config overrides, so the notebooks remain the single source of truth
for model/dataset/training code. Runtime outputs (artifacts/, embeddings/,
work/, splits/, data/, ledger.jsonl) are gitignored; code and configs/ are
tracked.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

EXP_ROOT = Path(__file__).resolve().parent
NOTEBOOKS = EXP_ROOT.parent / "notebooks"
WORK = EXP_ROOT / "work"            # cwd while exec'ing notebooks
ARTIFACTS = EXP_ROOT / "artifacts"  # per-run checkpoints/configs/logs
EMBEDDINGS = EXP_ROOT / "embeddings"  # cached encoder outputs, one npz per run
LEDGER = EXP_ROOT / "ledger.jsonl"   # one JSON row per completed run
CONFIGS = EXP_ROOT / "configs"


def setup_dirs() -> None:
    for d in (WORK, ARTIFACTS, EMBEDDINGS, CONFIGS):
        d.mkdir(parents=True, exist_ok=True)


def point_data_root(data_root: Path) -> None:
    """Make the notebooks' default relative paths resolve while exec'ing.

    Notebook config cells check the DEFAULT "../dl_dataset/features" (and
    predict_*'s CKPT_PATH) before overrides are applied, so WORK/../dl_dataset
    must point at a real prepared dataset and WORK/../checkpoints must contain
    a placeholder autoencoder.pt.
    """
    setup_dirs()
    link = EXP_ROOT / "dl_dataset"
    if link.is_symlink():
        link.unlink()
    if not link.exists():
        os.symlink(data_root.resolve(), link)
    ckpt_dir = EXP_ROOT / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    placeholder = ckpt_dir / "autoencoder.pt"
    if not placeholder.exists():
        placeholder.touch()


def run_id(phase: str, config: dict[str, Any], split_id: str, seed: int) -> str:
    blob = json.dumps({"phase": phase, "config": config, "split_id": split_id,
                       "seed": seed}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


class Ledger:
    """JSONL run ledger; concurrent appends are serialized with flock so
    cluster shards can share one file."""

    def __init__(self, path: Path = LEDGER) -> None:
        self.path = path
        self._rows: list[dict[str, Any]] | None = None

    def rows(self) -> list[dict[str, Any]]:
        if self._rows is None:
            self._rows = []
            if self.path.exists():
                for line in self.path.read_text().splitlines():
                    line = line.strip()
                    if line:
                        try:
                            self._rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
        return self._rows

    def has(self, rid: str) -> bool:
        return any(r.get("run_id") == rid and r.get("status") == "ok"
                   for r in self.rows())

    def row(self, rid: str) -> dict[str, Any] | None:
        for r in self.rows():
            if r.get("run_id") == rid:
                return r
        return None

    def append(self, row: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            fh.write(json.dumps(row, default=str) + "\n")
            fcntl.flock(fh, fcntl.LOCK_UN)
        self._rows = None


def exec_notebook(nb_name: str, overrides: dict[str, Any], *,
                  config_cell: int = 2, stop_after: int | None = None,
                  log_path: Path | None = None) -> dict[str, Any]:
    """Exec the code cells of a notebook in one namespace.

    Cells up to and including `config_cell` run first; `overrides` are then
    injected into the namespace (rebinding the config variables) before the
    remaining cells run. `stop_after` ends execution after that cell index.
    """
    nb_path = NOTEBOOKS / nb_name
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"])
             if c["cell_type"] == "code"]
    ns: dict[str, Any] = {"__name__": "__main__", "__file__": str(nb_path)}
    log_fh = open(log_path, "w", encoding="utf-8") if log_path else None
    prev_cwd = os.getcwd()
    try:
        os.chdir(WORK)
        for i, src in cells:
            if stop_after is not None and i > stop_after:
                break
            with contextlib.redirect_stdout(log_fh if log_fh else sys.stdout):
                exec(compile(src, f"{nb_name}#cell{i}", "exec"), ns)
            if i == config_cell:
                ns.update(overrides)
    except Exception:
        if log_fh:
            log_fh.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
            sys.stderr.write("---- notebook log tail ----\n" + "\n".join(tail) + "\n")
        raise
    finally:
        os.chdir(prev_cwd)
        if log_fh:
            log_fh.close()
    return ns


def load_split(split_dir: Path) -> dict[str, Any]:
    return json.loads((split_dir / "split.json").read_text(encoding="utf-8"))


def label_table(labels_dir: Path, names: list[str]) -> dict[str, dict[str, float]]:
    """name -> {label_key: value} for every plot in names."""
    out: dict[str, dict[str, float]] = {}
    for name in names:
        with open(labels_dir / f"{name}.json", encoding="utf-8") as fh:
            out[name] = {k: float(v) for k, v in json.load(fh)["labels"].items()}
    return out


def label_keys(labels_dir: Path) -> list[str]:
    with open(sorted(labels_dir.glob("*.json"))[0], encoding="utf-8") as fh:
        return sorted(json.load(fh)["labels"].keys())


def r2_score(y: Any, p: Any) -> float | None:
    import numpy as np
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    tot = float(np.sum((y - y.mean()) ** 2))
    if tot <= 0:
        return None
    return 1.0 - float(np.sum((y - p) ** 2)) / tot


def rmse(y: Any, p: Any) -> float:
    import numpy as np
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return float(np.sqrt(np.mean((y - p) ** 2)))
