"""Paired identity-cluster bootstrap for the fixed set of completed runs."""
import argparse
import json
from pathlib import Path

import numpy as np

from summarize_matrix import COMPARISONS, read_runs


def bundles(root, epochs):
    found = {}
    for run in sorted(root.glob(f"*_e{epochs}_seed*")):
        if not (run / "completed").is_file() or run.name.startswith("smoke_"):
            continue
        seed = json.loads((run / "manifest.json").read_text(encoding="utf-8"))["config"]["seed"]
        for p in run.glob("*_queries.npz"):
            found[(seed, p.name.removesuffix("_queries.npz"))] = p
    return found


def paired_rows(files, treatment, control, metric, hard_only):
    rows, ids = [], None
    seeds = sorted({seed for seed, arm in files if arm == treatment and (seed, control) in files})
    for seed in seeds:
        with np.load(files[(seed, treatment)]) as a, np.load(files[(seed, control)]) as b:
            for key in ("id", "camera", "hard"):
                if not np.array_equal(a[key], b[key]):
                    raise ValueError(f"Unpaired queries for seed {seed}: {key}")
            delta = a[metric + "_ap"] - b[metric + "_ap"]
            if hard_only:
                delta = delta[a["hard"]]
                group = a["id"][a["hard"]]
            else:
                group = a["id"]
            if ids is None:
                ids = group
            elif not np.array_equal(ids, group):
                raise ValueError("Query order or hard membership differs across seeds")
            rows.append(delta)
    return rows, ids


def interval(rows, ids, iterations):
    scores = np.stack(rows)
    valid = np.isfinite(scores).all(0)
    scores = scores[:, valid].mean(0)
    groups = np.unique(ids[valid], return_inverse=True)[1]
    totals = np.bincount(groups, weights=scores)
    counts = np.bincount(groups)
    rng = np.random.default_rng(503)
    choice = rng.integers(0, len(counts), size=(iterations, len(counts)))
    boot = totals[choice].sum(1) / counts[choice].sum(1)
    return {"seeds": len(rows), "identity_clusters": len(counts), "queries": int(valid.sum()),
            "average_difference_pp": 100 * float(scores.mean()),
            "cluster_bootstrap_95_pp": list(100 * np.quantile(boot, [0.025, 0.975]))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=10000)
    args = parser.parse_args()
    read_runs(args.runs, args.epochs)
    files = bundles(args.runs, args.epochs)
    output = {}
    for name, treatment, control in COMPARISONS:
        results = {}
        for desc, metric, hard in (("fused", "fused", False),
                                   ("anchor_hard_fused", "fused", True),
                                   ("base_specific", "base_specific", False),
                                   ("specific", "specific", False)):
            rows, ids = paired_rows(files, treatment, control, metric, hard)
            if rows:
                results[desc] = interval(rows, ids, args.iterations)
        if results:
            output[name] = results
    print(json.dumps(output, indent=2))

