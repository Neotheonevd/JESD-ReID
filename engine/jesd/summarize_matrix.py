"""Summarize paired end-point metrics without selecting checkpoints or seeds."""
import argparse
import json
from pathlib import Path
from statistics import mean


METRICS = (
    ("deployment mAP", ("deployment", "mAP")),
    ("fused mAP", ("fused", "mAP")),
    ("fused hard mAP", ("fused", "anchor_hard_mAP")),
    ("common mAP", ("common", "mAP")),
    ("common cross-modal joint-input mAP", ("common_cross_joint", "mean", "mAP")),
    ("common cross-modal single-source mAP", ("common_cross_single", "mean", "mAP")),
    ("specific mAP", ("specific", "mAP")),
)
COMPARISONS = (
    ("shared coding with OT off", "shared_off", "independent_off"),
    ("feature OT on a shared code", "shared_feature", "shared_off"),
    ("relational OT on a shared code", "shared_relation", "shared_off"),
    ("relational versus feature OT", "shared_relation", "shared_feature"),
    ("relational OT on independent codes", "independent_relation", "independent_off"),
)


def read_runs(path, epochs):
    runs = {}
    identity = {}
    for candidate in sorted(path.glob(f"*_e{epochs}_seed*")):
        if not (candidate / "completed").is_file() or candidate.name.startswith("smoke_"):
            continue
        manifest = json.loads((candidate / "manifest.json").read_text(encoding="utf-8"))
        setup = manifest["config"]
        seed = setup["seed"]
        pairing = (
            manifest["checkpoint_sha256"], manifest["flip"], manifest["source_hashes"],
            setup["decoder"], setup["max_steps"], setup["batch"], setup["workers"],
            setup["ot_weight"], setup["shared_id_weight"], setup.get("predict_weight", 0.),
            setup.get("decoded_id_weight", 0.), setup.get("contrastive_ot", False),
            setup.get("readout", "all"),
            setup.get("native_projection", False),
            manifest["frozen_anchor"],
        )
        if identity.setdefault(seed, pairing) != pairing:
            raise ValueError(f"Seed {seed} has incompatible runs.")
        loaded = json.loads((candidate / "results.json").read_text(encoding="utf-8"))
        destination = runs.setdefault(seed, {})
        if set(loaded) & set(destination):
            raise ValueError(f"Seed {seed} has multiple results for the same arm.")
        destination.update(loaded)
    return runs


def metric(arm, keys):
    for key in keys:
        if key == "deployment" and key not in arm:
            key = "fused"
        arm = arm[key]
    return arm


def summarize(runs):
    report = {}
    for name, treatment, control in COMPARISONS:
        report[name] = {}
        paired = {seed: data for seed, data in runs.items()
                  if treatment in data and control in data}
        if not paired:
            continue
        for label, keys in METRICS:
            rows = {seed: {"treatment": metric(data[treatment], keys),
                           "control": metric(data[control], keys)}
                    for seed, data in paired.items()}
            for row in rows.values():
                row["difference_pp"] = row["treatment"] - row["control"]
            report[name][label] = {"seeds": rows, "mean_difference_pp":
                                   mean(x["difference_pp"] for x in rows.values())}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    print(json.dumps(summarize(read_runs(args.runs, args.epochs)), indent=2))

