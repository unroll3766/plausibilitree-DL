"""Experiment harness CLI (experiments/ tooling, not production code).

Drives the notebooks in notebooks/ to answer:
  Q1: which encoder architecture + hyperparameters give the richest embeddings
  Q2: best architecture + hyperparameters per plot-level regression label

Protocol: all model selection uses ONLY an internal seeded split of the
training data (see `split`). The owner's external val/test sets are never
touched by this harness.

Phases (each resumable; a finished run_id is skipped on re-run):
  split       make train/val symlink dirs + split.json manifest from a
              prepared dataset (features/ + labels/)
  train_ae    train one autoencoder config via autoencoder.ipynb
  embed       cache frozen-encoder embeddings (train+val) for a trained run
  probe       MLP probe heads on cached embeddings, per label (Q1 + Q2 cheap part)
  supervised  end-to-end supervised regression via train_pointnet.ipynb (Q2)
  ridge       non-DL floor: handcrafted plot features + closed-form ridge (Q2)
  rank        embed + probe every ok train_ae run of a split, then print the
              encoder ranking (Q1 selection metric: probe val R2 per label)
  status      summarize the ledger

Grid mode: --grid configs/x.json --shard i/n runs a list of configs; shards
append to the same flock-protected ledger, so run shards as parallel jobs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expcommon as ec  # noqa: E402


# ---------------------------------------------------------------------------
# split
# ---------------------------------------------------------------------------

def make_split(data_root: Path, out: Path, seed: int, val_frac: float,
               subset: int | None) -> str:
    feats = sorted((data_root / "features").glob("*.npz"))
    if not feats:
        raise FileNotFoundError(f"no features in {data_root / 'features'}")
    uids = [f.stem for f in feats]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uids))
    n_val = max(1, int(round(len(uids) * val_frac))) if len(uids) > 1 else 0
    val_uids = sorted(uids[i] for i in perm[:n_val])
    train_uids = sorted(uids[i] for i in perm[n_val:])
    if subset is not None:
        take = rng.permutation(len(train_uids))[: subset]
        train_uids = sorted(train_uids[i] for i in take)
    for split_name, names in (("train", train_uids), ("val", val_uids)):
        for kind in ("features", "labels"):
            d = out / split_name / kind
            d.mkdir(parents=True, exist_ok=True)
            ext = ".npz" if kind == "features" else ".json"
            for name in names:
                src = data_root / kind / f"{name}{ext}"
                dst = d / f"{name}{ext}"
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                os.symlink(src.resolve(), dst)
    blob = json.dumps({"uids": uids, "seed": seed, "val_frac": val_frac,
                       "subset": subset}, sort_keys=True)
    split_id = hashlib.sha1(blob.encode()).hexdigest()[:16]
    manifest = {"split_id": split_id, "seed": seed, "val_frac": val_frac,
                "subset": subset, "data_root": str(data_root.resolve()),
                "n_train": len(train_uids), "n_val": len(val_uids),
                "train_uids": train_uids, "val_uids": val_uids}
    out.mkdir(parents=True, exist_ok=True)
    (out / "split.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"split {split_id}: {len(train_uids)} train / {len(val_uids)} val "
          f"(seed={seed}, val_frac={val_frac}, subset={subset}) -> {out}")
    return split_id


# ---------------------------------------------------------------------------
# train_ae / embed
# ---------------------------------------------------------------------------

def train_ae(config: dict[str, Any], split_dir: Path, ledger: ec.Ledger) -> str:
    split = ec.load_split(split_dir)
    split_id = split["split_id"]
    seed = int(config.get("SEED", 42))
    rid = ec.run_id("train_ae", config, split_id, seed)
    art = ec.ARTIFACTS / rid
    if ledger.has(rid) and (art / "ckpt.pt").exists():
        print(f"skip train_ae {rid} (already done)")
        return rid
    art.mkdir(parents=True, exist_ok=True)
    (art / "config.json").write_text(json.dumps(config, indent=2, default=str))
    ec.point_data_root(Path(split["data_root"]))
    overrides = dict(config)
    overrides.update({
        "FEATURES_DIR": str(split_dir / "train" / "features"),
        "VAL_FEATURES_DIR": str(split_dir / "val" / "features"),
        "CKPT_PATH": str(art / "ckpt.pt"),
        "INIT_CKPT_PATH": None,
        "N_SAMPLES": "all",
    })
    t0 = time.time()
    ns = ec.exec_notebook("autoencoder.ipynb", overrides,
                          log_path=art / "run.log")
    wall = time.time() - t0
    history = ns.get("history", {})
    best_val = ns.get("best_val")
    final_val = history.get("val", [None])[-1] if history.get("val") else None
    if best_val is None or best_val == float("inf"):
        best_val = final_val  # PATIENCE=None: notebook never updates best_val
    row = {
        "run_id": rid, "phase": "train_ae", "status": "ok", "config": config,
        "split_id": split_id, "seed": seed, "wall_seconds": round(wall, 1),
        "metrics": {
            "val_loss": best_val,
            "epochs_run": len(history.get("train", [])),
            "final_train_loss": history.get("train", [None])[-1],
            "final_val_loss": final_val,
        },
        "artifacts": {"ckpt": str(art / "ckpt.pt"), "log": str(art / "run.log")},
    }
    ledger.append(row)
    print(f"train_ae {rid}: val_loss={row['metrics']['val_loss']} "
          f"epochs={row['metrics']['epochs_run']} wall={wall:.1f}s")
    return rid


def embed(rid: str, split_dir: Path, ledger: ec.Ledger) -> str:
    split = ec.load_split(split_dir)
    split_id = split["split_id"]
    src = ledger.row(rid)
    if src is None or src.get("phase") != "train_ae":
        raise SystemExit(f"run {rid} is not a completed train_ae run")
    config = src["config"]
    seed = int(config.get("SEED", 42))
    erid = ec.run_id("embed", {"train_ae_run": rid}, split_id, seed)
    out_npz = ec.EMBEDDINGS / f"{rid}.npz"
    if ledger.has(erid) and out_npz.exists():
        print(f"skip embed {erid} (already done)")
        return erid
    ec.point_data_root(Path(split["data_root"]))
    overrides = {
        "FEATURES_DIR": str(split_dir / "train" / "features"),
        "LABELS_DIR": str(split_dir / "train" / "labels"),
        "VAL_FEATURES_DIR": str(split_dir / "val" / "features"),
        "VAL_LABELS_DIR": str(split_dir / "val" / "labels"),
        "CKPT_PATH": str(ec.ARTIFACTS / rid / "ckpt.pt"),
        "EXTRA_DIMS": config.get("EXTRA_DIMS", []),
        "N_POINTS": config["N_POINTS"],
        "LABEL_KEY": "NUM_TREES",
        "N_SAMPLES": "all",
        "EMBED_BATCH": 64,
        "SEED": seed,
    }
    ns = ec.exec_notebook("predict_from_embeddings.ipynb", overrides,
                          stop_after=4, log_path=ec.ARTIFACTS / rid / "embed.log")
    import torch
    model = ns["model"]
    ds_cls = ns["PlotDataset"]
    train_ds = ns["dataset"]
    val_ds = ds_cls(overrides["VAL_FEATURES_DIR"], overrides["VAL_LABELS_DIR"],
                    "NUM_TREES", overrides["EXTRA_DIMS"], overrides["N_POINTS"])

    def embed_ds(ds) -> Any:
        zs = []
        with torch.no_grad():
            for off in range(0, len(ds), overrides["EMBED_BATCH"]):
                chunk = torch.stack([ds[i][0] for i in
                                     range(off, min(off + overrides["EMBED_BATCH"], len(ds)))])
                zs.append(model.encode(chunk.to(ns["device"])).cpu())
        return torch.cat(zs).numpy()

    t0 = time.time()
    z_train = embed_ds(train_ds)
    z_val = embed_ds(val_ds)
    ec.EMBEDDINGS.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, Z_train=z_train, Z_val=z_val,
             names_train=np.array(train_ds.names), names_val=np.array(val_ds.names))
    ledger.append({
        "run_id": erid, "phase": "embed", "status": "ok",
        "train_ae_run": rid, "split_id": split_id, "seed": seed,
        "wall_seconds": round(time.time() - t0, 1),
        "metrics": {"latent_dim": int(z_train.shape[1]), "n_train": int(z_train.shape[0]),
                    "n_val": int(z_val.shape[0])},
        "artifacts": {"embeddings": str(out_npz)},
    })
    print(f"embed {erid}: Z_train{z_train.shape} Z_val{z_val.shape} -> {out_npz}")
    return erid


# ---------------------------------------------------------------------------
# probe (Q1 + cheap Q2): MLP heads on cached frozen embeddings
# ---------------------------------------------------------------------------

def build_head(latent_dim: int, hidden: int, dropout: float) -> Any:
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(latent_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, 1),
    )


def probe(embed_run: str, split_dir: Path, heads: list[dict[str, Any]],
          labels: list[str] | str, ledger: ec.Ledger) -> None:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    if isinstance(labels, str):
        labels = [labels]  # grids may say "labels": "all" instead of ["all"]
    split = ec.load_split(split_dir)
    split_id = split["split_id"]
    z = np.load(ec.EMBEDDINGS / f"{embed_run}.npz")
    z_train, z_val = z["Z_train"], z["Z_val"]
    names_train = [str(n) for n in z["names_train"]]
    names_val = [str(n) for n in z["names_val"]]
    table_tr = ec.label_table(split_dir / "train" / "labels", names_train)
    table_va = ec.label_table(split_dir / "val" / "labels", names_val)
    if labels == ["all"]:
        labels = sorted(next(iter(table_tr.values())).keys())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for label in labels:
        y_tr = np.array([table_tr[n][label] for n in names_train], dtype=np.float32)
        y_va = np.array([table_va[n][label] for n in names_val], dtype=np.float32)
        mu, sd = float(y_tr.mean()), float(y_tr.std())
        if sd <= 0:
            sd = 1.0
        y_tr_f = (y_tr - mu) / sd
        for head in heads:
            cfg = {"embed_run": embed_run, "label": label, "head": head}
            rid = ec.run_id("probe", cfg, split_id, 42)
            if ledger.has(rid):
                print(f"skip probe {rid} (already done)")
                continue
            torch.manual_seed(42)
            d = z_train.shape[1]
            model = build_head(d, head["hidden"], head.get("dropout", 0.0)).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=head["lr"])
            crit = torch.nn.MSELoss()
            tr_loader = DataLoader(TensorDataset(torch.from_numpy(z_train),
                                                 torch.from_numpy(y_tr_f)),
                                   batch_size=head.get("batch", 64), shuffle=True)
            va_x = torch.from_numpy(z_val).to(device)
            va_y = torch.from_numpy(((y_va - mu) / sd).astype(np.float32)).to(device)
            best_val = float("inf")
            bad = 0
            t0 = time.time()
            for _ in range(head["epochs"]):
                model.train()
                for xb, yb in tr_loader:
                    xb, yb = xb.to(device), yb.to(device)[:, None]
                    opt.zero_grad()
                    loss = crit(model(xb), yb)
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    vloss = crit(model(va_x), va_y[:, None]).item()
                if vloss < best_val:
                    best_val, bad = vloss, 0
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    if bad > head.get("patience", 20):
                        break
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                p_va = model(va_x).squeeze(-1).cpu().numpy() * sd + mu
                p_tr = model(torch.from_numpy(z_train).to(device)).squeeze(-1).cpu().numpy() * sd + mu
            ledger.append({
                "run_id": rid, "phase": "probe", "status": "ok", "config": cfg,
                "split_id": split_id, "seed": 42,
                "wall_seconds": round(time.time() - t0, 1),
                "metrics": {"label": label,
                            "val_r2": ec.r2_score(y_va, p_va), "val_rmse": ec.rmse(y_va, p_va),
                            "train_r2": ec.r2_score(y_tr, p_tr)},
            })
            print(f"probe {rid}: {label} val R2={ec.r2_score(y_va, p_va):.4f} "
                  f"RMSE={ec.rmse(y_va, p_va):.4g}")


# ---------------------------------------------------------------------------
# supervised end-to-end (Q2 baseline) via train_pointnet.ipynb
# ---------------------------------------------------------------------------

def supervised(config: dict[str, Any], split_dir: Path, ledger: ec.Ledger) -> str:
    split = ec.load_split(split_dir)
    split_id = split["split_id"]
    seed = int(config.get("SEED", 42))
    rid = ec.run_id("supervised", config, split_id, seed)
    if ledger.has(rid):
        print(f"skip supervised {rid} (already done)")
        return rid
    art = ec.ARTIFACTS / rid
    art.mkdir(parents=True, exist_ok=True)
    (art / "config.json").write_text(json.dumps(config, indent=2, default=str))
    ec.point_data_root(Path(split["data_root"]))
    overrides = dict(config)
    overrides.update({
        "FEATURES_DIR": str(split_dir / "train" / "features"),
        "LABELS_DIR": str(split_dir / "train" / "labels"),
        "VAL_FEATURES_DIR": str(split_dir / "val" / "features"),
        "VAL_LABELS_DIR": str(split_dir / "val" / "labels"),
        "N_SAMPLES": "all",
    })
    t0 = time.time()
    ns = ec.exec_notebook("train_pointnet.ipynb", overrides,
                          log_path=art / "run.log")
    wall = time.time() - t0
    tv, pv = ns.get("trues_va"), ns.get("preds_va")
    best_val = ns.get("best_val")
    if best_val is None or best_val == float("inf"):
        best_val = None  # PATIENCE=None: notebook never updates best_val
    metrics: dict[str, Any] = {"val_loss": best_val}
    if tv is not None:
        metrics["val_r2"] = ec.r2_score(tv, pv)
        metrics["val_rmse"] = ec.rmse(tv, pv)
        metrics["label"] = config.get("LABEL_KEY")
    ledger.append({
        "run_id": rid, "phase": "supervised", "status": "ok", "config": config,
        "split_id": split_id, "seed": seed, "wall_seconds": round(wall, 1),
        "metrics": metrics, "artifacts": {"log": str(art / "run.log")},
    })
    print(f"supervised {rid}: {metrics}")
    return rid


# ---------------------------------------------------------------------------
# ridge floor (Q2 non-DL baseline), pure numpy
# ---------------------------------------------------------------------------

# *_id dims are per-object identifiers, not signal (a model could count unique
# tree_ids, which is the NUM_TREES label) - never used as features.
EXTRA_STAT_DIMS = ("height_above_ground", "semantic_code", "classification")


def plot_features(npz_path: Path, variant: str = "nonid") -> np.ndarray:
    """Handcrafted per-plot features. variant "xyz": point count + xyz stats only;
    "nonid": additionally per-dim stats for EXTRA_STAT_DIMS + semantic_code histogram."""
    with np.load(npz_path) as z:
        pts = z["points"].astype(np.float64)
        cols = [np.array([len(pts)])]
        cols.append(pts.mean(axis=0))
        cols.append(pts.std(axis=0))
        cols.append(pts.min(axis=0))
        cols.append(pts.max(axis=0))
        if variant == "nonid":
            for dim in EXTRA_STAT_DIMS:
                if dim in z.files:
                    v = z[dim].astype(np.float64)
                    cols.append(np.array([v.mean(), v.std(), v.max()]))
                    if dim == "semantic_code":
                        codes, counts = np.unique(v.astype(int), return_counts=True)
                        hist = np.zeros(8)
                        hist[codes % 8] = counts / max(len(v), 1)
                        cols.append(hist)
        return np.concatenate(cols)


def ridge_run(split_dir: Path, lambdas: list[float], labels: list[str] | str,
              variants: list[str], ledger: ec.Ledger) -> None:
    if isinstance(labels, str):
        labels = [labels]  # grids may say "labels": "all" instead of ["all"]
    split = ec.load_split(split_dir)
    split_id = split["split_id"]
    for variant in variants:
        _ridge_variant(split_dir, split_id, variant, lambdas, labels, ledger)


def _ridge_variant(split_dir: Path, split_id: str, variant: str,
                   lambdas: list[float], labels: list[str],
                   ledger: ec.Ledger) -> None:
    tr_f = sorted((split_dir / "train" / "features").glob("*.npz"))
    va_f = sorted((split_dir / "val" / "features").glob("*.npz"))
    names_tr = [f.stem for f in tr_f]
    names_va = [f.stem for f in va_f]
    X_tr = np.stack([plot_features(f, variant) for f in tr_f])
    X_va = np.stack([plot_features(f, variant) for f in va_f])
    mu, sd = X_tr.mean(axis=0), X_tr.std(axis=0)
    sd[sd == 0] = 1.0
    X_tr = (X_tr - mu) / sd
    X_va = (X_va - mu) / sd
    X_tr = np.column_stack([X_tr, np.ones(len(X_tr))])
    X_va = np.column_stack([X_va, np.ones(len(X_va))])
    table_tr = ec.label_table(split_dir / "train" / "labels", names_tr)
    table_va = ec.label_table(split_dir / "val" / "labels", names_va)
    if labels == ["all"]:
        labels = sorted(next(iter(table_tr.values())).keys())
    for label in labels:
        y_tr = np.array([table_tr[n][label] for n in names_tr])
        y_va = np.array([table_va[n][label] for n in names_va])
        best = None
        for lam in lambdas:
            w = np.linalg.solve(X_tr.T @ X_tr + lam * np.eye(X_tr.shape[1]),
                                X_tr.T @ y_tr)
            p_va = X_va @ w
            r2 = ec.r2_score(y_va, p_va)
            if best is None or (r2 is not None and r2 > best[0]):
                best = (r2 if r2 is not None else float("-inf"), lam, p_va)
        r2, lam, p_va = best
        rid = ec.run_id("ridge", {"label": label, "lambdas": lambdas,
                                  "variant": variant}, split_id, 42)
        if ledger.has(rid):
            print(f"skip ridge {rid} (already done)")
            continue
        ledger.append({
            "run_id": rid, "phase": "ridge", "status": "ok",
            "config": {"label": label, "lambdas": lambdas, "variant": variant},
            "split_id": split_id, "seed": 42, "wall_seconds": 0.0,
            "metrics": {"label": label, "variant": variant,
                        "n_features": int(X_tr.shape[1]), "best_lambda": lam,
                        "val_r2": r2, "val_rmse": ec.rmse(y_va, p_va)},
        })
        print(f"ridge {rid}: [{variant}] {label} lambda={lam} val R2={r2:.4f}")


# ---------------------------------------------------------------------------
# rank: embed + probe all finished encoders of a split, print the ranking
# ---------------------------------------------------------------------------

def rank(split_dir: Path, probe_grid_path: Path, ledger: ec.Ledger) -> None:
    split = ec.load_split(split_dir)
    split_id = split["split_id"]
    ae_rows = [r for r in ledger.rows()
               if r.get("phase") == "train_ae" and r.get("status") == "ok"
               and r.get("split_id") == split_id]
    if not ae_rows:
        raise SystemExit(f"no ok train_ae runs for split {split_id} in the ledger")
    grid = json.loads(probe_grid_path.read_text(encoding="utf-8"))
    heads = grid["heads"]
    labels = grid.get("labels", ["all"])
    for row in ae_rows:
        rid = row["run_id"]
        embed(rid, split_dir, ledger)
        probe(rid, split_dir, heads, labels, ledger)

    rows = ledger.rows()
    probes = [r for r in rows if r.get("phase") == "probe" and r.get("status") == "ok"]
    print(f"\n== encoder ranking, split {split_id} "
          f"(selection = best-head probe val R2 per label) ==")
    table = []
    for row in ae_rows:
        rid = row["run_id"]
        cfg = row["config"]
        per_label: dict[str, float] = {}
        for p in probes:
            if p["config"].get("embed_run") != rid:
                continue
            lab = p["metrics"]["label"]
            r2 = p["metrics"].get("val_r2")
            if r2 is not None and (lab not in per_label or r2 > per_label[lab]):
                per_label[lab] = r2
        mean_r2 = float(np.mean(list(per_label.values()))) if per_label else float("nan")
        table.append((mean_r2, rid, cfg, row, per_label))
    for mean_r2, rid, cfg, row, per_label in sorted(table, reverse=True,
                                                    key=lambda t: t[0]):
        labs = "  ".join(f"{k}={v:.4f}" for k, v in sorted(per_label.items()))
        print(f"{rid}  {cfg.get('ARCH', '?'):10s} meanR2={mean_r2:.4f}  "
              f"val_loss={row['metrics'].get('val_loss')}  wall={row['wall_seconds']}s")
        print(f"    {labs}")
    labels_all = sorted({p["metrics"]["label"] for p in probes})
    print("\n== per-label best encoder ==")
    for lab in labels_all:
        cand = [(p["metrics"]["val_r2"], p["config"]["embed_run"]) for p in probes
                if p["metrics"].get("label") == lab
                and p["metrics"].get("val_r2") is not None]
        if cand:
            best_r2, best_rid = max(cand)
            print(f"  {lab}: best val R2={best_r2:.4f}  (encoder {best_rid})")


# ---------------------------------------------------------------------------
# grid expansion + CLI
# ---------------------------------------------------------------------------

def expand_grid(grid: dict[str, Any]) -> list[dict[str, Any]]:
    defaults = grid.get("defaults", {})
    runs = []
    for run in grid["runs"]:
        cfg = dict(defaults)
        cfg.update(run)
        if "labels" in grid:  # e.g. supervised per label
            for label in grid["labels"]:
                c = dict(cfg)
                c["LABEL_KEY"] = label
                runs.append(c)
        else:
            runs.append(cfg)
    return runs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("split")
    p.add_argument("--data-root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--subset", type=int, default=None,
                   help="keep only this many train plots (screening subsets)")

    for name in ("train_ae", "supervised"):
        p = sub.add_parser(name)
        p.add_argument("--split", required=True, type=Path)
        g = p.add_mutually_exclusive_group(required=True)
        g.add_argument("--config", type=Path, help="single config JSON (overrides)")
        g.add_argument("--grid", type=Path, help="grid JSON with defaults+runs")
        p.add_argument("--shard", default="0/1", help="i/n slice of the grid runs")

    p = sub.add_parser("embed")
    p.add_argument("--run-id", required=True)
    p.add_argument("--split", required=True, type=Path)

    p = sub.add_parser("probe")
    p.add_argument("--embed-run", required=True)
    p.add_argument("--split", required=True, type=Path)
    p.add_argument("--grid", required=True, type=Path,
                   help='{"heads": [...], "labels": "all" | [...]}')

    p = sub.add_parser("ridge")
    p.add_argument("--split", required=True, type=Path)
    p.add_argument("--grid", required=True, type=Path,
                   help='{"lambdas": [...], "labels": "all" | [...], '
                        '"variants": ["xyz", "nonid"]}')

    p = sub.add_parser("rank")
    p.add_argument("--split", required=True, type=Path)
    p.add_argument("--probe-grid", type=Path,
                   default=ec.CONFIGS / "phaseC_probe_heads.json",
                   help="probe head grid used to rank encoders")

    sub.add_parser("status")

    args = ap.parse_args()
    ec.setup_dirs()
    ledger = ec.Ledger()
    if getattr(args, "split", None) is not None:
        args.split = Path(args.split).resolve()  # notebook exec chdirs; paths must be absolute

    if args.cmd == "split":
        make_split(Path(args.data_root), Path(args.out), args.seed,
                   args.val_frac, args.subset)
        return 0

    if args.cmd == "status":
        rows = ledger.rows()
        by_phase: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_phase.setdefault(r["phase"], []).append(r)
        for phase, rs in sorted(by_phase.items()):
            print(f"== {phase}: {len(rs)} runs")
            for r in rs:
                m = r.get("metrics", {})
                keys = {k: (round(v, 5) if isinstance(v, float) else v)
                        for k, v in m.items() if k in ("val_loss", "val_r2", "val_rmse", "label")}
                print(f"  {r['run_id']}  {keys}")
        if not rows:
            print("ledger empty")
        return 0

    if args.cmd == "train_ae":
        if args.config:
            cfgs = [json.loads(args.config.read_text())]
        else:
            grid = json.loads(args.grid.read_text())
            i, n = (int(x) for x in args.shard.split("/"))
            cfgs = expand_grid(grid)[i::n]
        for cfg in cfgs:
            train_ae(cfg, Path(args.split), ledger)
        return 0

    if args.cmd == "supervised":
        if args.config:
            cfgs = [json.loads(args.config.read_text())]
        else:
            grid = json.loads(args.grid.read_text())
            i, n = (int(x) for x in args.shard.split("/"))
            cfgs = expand_grid(grid)[i::n]
        for cfg in cfgs:
            supervised(cfg, Path(args.split), ledger)
        return 0

    if args.cmd == "embed":
        embed(args.run_id, Path(args.split), ledger)
        return 0

    if args.cmd == "probe":
        grid = json.loads(args.grid.read_text())
        probe(args.embed_run, Path(args.split), grid["heads"],
              grid.get("labels", ["all"]), ledger)
        return 0

    if args.cmd == "ridge":
        grid = json.loads(args.grid.read_text())
        ridge_run(Path(args.split), grid["lambdas"], grid.get("labels", ["all"]),
                  grid.get("variants", ["nonid"]), ledger)
        return 0

    if args.cmd == "rank":
        rank(Path(args.split), Path(args.probe_grid), ledger)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
