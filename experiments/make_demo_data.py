"""Build a small synthetic plausibilitree run dir for local harness validation.

Fixture mirrors tests/run_all.py (write_laz/write_plot) but generates many
plots with varying labels so regression metrics are non-degenerate. Output is
a valid run_pipeline.py-style folder that prepare.py accepts.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

CANONICAL_DIMS = [  # name, dtype — mirrors plausibilitree schema.py
    ("tree_id", np.int32), ("shrub_id", np.int32), ("semantic_code", np.int8),
    ("classification", np.uint8), ("branch_code", np.int8),
    ("branch_id", np.int32), ("height_above_ground", np.float32),
]


def write_laz(path: Path, xyz: np.ndarray, sem: np.ndarray) -> None:
    import laspy

    path.parent.mkdir(parents=True, exist_ok=True)
    header = laspy.LasHeader(point_format=0, version="1.4")
    header.scales = [0.001, 0.001, 0.001]
    header.offsets = xyz.min(axis=0) if len(xyz) else [0.0, 0.0, 0.0]
    header.add_extra_dims([laspy.ExtraBytesParams(name=n, type=dt)
                           for n, dt in CANONICAL_DIMS])
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    n = len(xyz)
    las.tree_id = np.ones(n, dtype=np.int32)
    las.shrub_id = np.zeros(n, dtype=np.int32)
    las.semantic_code = sem.astype(np.int8)
    las.classification = np.full(n, 5, dtype=np.uint8)
    las.branch_code = np.zeros(n, dtype=np.int8)
    las.branch_id = np.zeros(n, dtype=np.int32)
    las.height_above_ground = xyz[:, 2].astype(np.float32)
    las.write(path)


def write_plot(root: Path, uid: str, xyz: np.ndarray, sem: np.ndarray,
               labels: dict) -> None:
    write_laz(root / uid / "plot_placement" / "las" / f"{uid}_understory.laz",
              xyz, sem)
    info = dict(labels)
    info["BOUNDING_BOX"] = ([float(xyz[:, i].min()) for i in range(3)]
                             + [float(xyz[:, i].max()) for i in range(3)])
    info["meta"] = {"plot_uid": uid, "coordinate_system": "local", "units": "meters"}
    tdir = root / uid / "plot_placement" / "textual"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / f"{uid}_info.json").write_text(json.dumps(info, indent=2))
    (tdir / f"{uid}_scene.json").write_text(json.dumps({"plot_uid": uid, "geo": None}))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-plots", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    shutil.rmtree(args.out, ignore_errors=True)
    args.out.mkdir(parents=True)
    rng = np.random.default_rng(args.seed)
    for k in range(args.n_plots):
        uid = f"plot_{k + 1:03d}"
        n = int(rng.integers(200, 800))
        ntree = int(rng.integers(2, 9))
        pts = [rng.uniform(0, 10, size=(n, 3))]
        for _ in range(ntree):  # vertical trunk-ish blobs
            cx, cy = rng.uniform(0, 10, 2)
            h = rng.uniform(3, 12)
            m = int(rng.integers(20, 60))
            pts.append(np.column_stack([rng.normal(cx, 0.4, m),
                                        rng.normal(cy, 0.4, m),
                                        rng.uniform(0, h, m)]))
        xyz = np.vstack(pts)
        xyz[:, 2] = np.clip(xyz[:, 2], 0, 15)
        sem = rng.integers(0, 4, size=len(xyz)).astype(np.int8)
        vol_trees = float(ntree * rng.uniform(4, 9) + len(xyz) * 0.01)
        labels = {
            "NUM_TREES": ntree, "NUM_SHRUBS": int(rng.integers(0, 5)),
            "BASAL_AREA": float(ntree * rng.uniform(0.05, 0.12)),
            "VOL_TREES": vol_trees,
            "VOL_TRUNK": float(vol_trees * 0.2),
            "VOL_BRANCH": float(vol_trees * 0.6),
            "VOL_FOLIAGE": float(vol_trees * 0.2),
            "VOL_SHRUB": float(rng.uniform(0.1, 1.0)),
            "VOL_GRASS": float(rng.uniform(5, 15)),
            "PLOT_SHAPE": "circle", "PLOT_AREA": 100.0,
        }
        write_plot(args.out, uid, xyz, sem, labels)
    print(f"wrote {args.n_plots} synthetic plots -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
