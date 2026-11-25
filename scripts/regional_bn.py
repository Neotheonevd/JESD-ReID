"""Paired RGBNT201 regional readouts before and after train-only final BN calibration."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np


SEEDS = (1111, 1112, 1113)
ARMS = ("shared_relation", "independent_relation")


def audit(controls):
    rows = {}
    order = None
    for arm in ARMS:
        rows[arm] = {}
        for seed in SEEDS:
            path = controls / f"seed{seed}_{arm}"
            with np.load(path / f"{arm}_queries.npz") as record:
                keys = np.stack([record["id"], record["camera"], record["hard"]])
                if order is None:
                    order = keys.copy()
                np.testing.assert_array_equal(order, keys)
                hard = record["hard"].astype(bool)
                base = 100 * record["base_ap"]
                full = 100 * record["base_specific_ap"]
                assert len(base) == 836 and hard.sum() == 250
                assert np.isfinite(full).all() and np.isfinite(base).all()
                stored = json.loads((path / "results.json").read_text())[arm]["deployment"]
                np.testing.assert_allclose(full.mean(), stored["mAP"], atol=1e-6)
                rows[arm][seed] = dict(base=float(base.mean()), full=float(full.mean()),
                                       hard_change=float((full-base)[hard].mean()),
                                       other_change=float((full-base)[~hard].mean()))
    return rows


def replay_setup(work, seed, arm, out):
    root = work.resolve()
    if root.name == "JESD_MIGRATION_20261121" and (root.parent / "engine/jesd").is_dir():
        root = root.parent
    flat = (root / "engine/jesd").is_dir()
    modules = root / "engine/jesd" if flat else root / "code_deploy"
    sys.path.insert(0, str(modules))
    import train_matched as runner
    trial = root / "controls" / f"seed{seed}_{arm}"
    record = root / "configs/RGBNT201/runs" / f"{seed}_{arm}.json" if flat else trial / "manifest.json"
    manifest = json.loads(record.read_text())
    for name, digest in manifest["source_hashes"].items():
        assert runner.checkpoint_hash(modules / name) == digest, name
    weight = root / "PTH/models" / f"{seed}_{arm}.pth" if flat else trial / f"{arm}.pth"
    args = argparse.Namespace(**manifest["config"])
    assets = root if flat else root.parent / "JESD_REBUTTAL_20261108"
    args.source = root if flat else assets / "manuscript_warm_transfer_src"
    args.config = root / "configs/RGBNT201/JESD.yml" if flat else root / "inference_config.yml"
    args.initial = assets / ("PTH/initial.pth" if flat else "decoded_common10/initial.pth")
    args.clip = assets / ("PTH/ViT-B-16.pt" if flat else "pretrained/ViT-B-16.pt")
    args.data = assets / "DATA"
    args.out, args.delta = out, weight
    assert args.seed == seed and args.arms == [arm] and args.decoder == "regional"
    assert args.readout == "specific" and not args.single_only and weight.is_file()
    return runner, args, trial, weight


def replay(work, seed, arm, out):
    import torch
    runner, args, trial, weight = replay_setup(work, seed, arm, out)
    native_evaluate = runner.evaluate

    def evaluate(system, test, flip, hard, query_file):
        from config import cfg
        from data import make_dataloader
        raw = native_evaluate(system, test, flip, hard, out / "inherited_queries.npz")
        reference = json.loads((trial / "results.json").read_text())[arm]["deployment"]["mAP"]
        if abs(raw["base_specific"]["mAP"] - reference) > .02:
            raise ValueError("Inherited BN does not reproduce the regional endpoint")
        runner.atomic_json(out / "inherited_scores.json", raw)
        _, clean, _, _, _, _, _ = make_dataloader(cfg)
        bn = system.model.bottleneck_coda
        values = []
        def capture(module, inputs, output):
            values.append(inputs[0].detach().cpu())
        hook = bn.register_forward_hook(capture)
        system.eval()
        try:
            with torch.inference_mode():
                for batch in clean:
                    for _, _, kwargs in runner.move_eval(batch, True):
                        system(**kwargs)
        finally:
            hook.remove()
        samples = torch.cat(values).double()
        assert len(clean.dataset) == 3951 and len(samples) == 7902 and torch.isfinite(samples).all()
        var, mean = torch.var_mean(samples, dim=0, unbiased=True)
        with torch.no_grad():
            bn.running_mean.copy_(mean)
            bn.running_var.copy_(var.clamp_min(1e-8))
        torch.save({"running_mean": bn.running_mean.cpu(), "running_var": bn.running_var.cpu(),
                    "delta_sha256": runner.checkpoint_hash(weight)}, out / "calibrated_bn.pt")
        return native_evaluate(system, test, flip, hard, query_file)

    with patch.object(runner, "evaluate", evaluate):
        runner.main(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--audit", type=Path, help="Analyze existing control scores without a GPU")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if args.audit:
        print(json.dumps(audit(args.audit), indent=2))
        return
    work = args.work.resolve()
    if (args.seed is None) != (args.arm is None):
        parser.error("Specify seed and arm together")
    if args.seed is not None:
        out = work / "regional_train_bn" / f"{args.seed}_{args.arm}"
        if not (out / "completed").is_file():
            replay(work, args.seed, args.arm, out)
        return
    paired = {}
    for seed in SEEDS:
        paired[seed] = {}
        for arm in ARMS:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--work", str(work),
                            "--seed", str(seed), "--arm", arm], check=True)
            folder = work / "regional_train_bn" / f"{seed}_{arm}"
            old = json.loads((folder / "inherited_scores.json").read_text())["base_specific"]["mAP"]
            new = json.loads((folder / "results.json").read_text())[arm]["deployment"]["mAP"]
            paired[seed][arm] = {"inherited_mAP": old, "calibrated_mAP": new, "change_pp": new-old}
    path = work / "regional_train_bn" / "paired.json"
    path.write_text(json.dumps(paired, indent=2))
    print(path.read_text())


if __name__ == "__main__":
    main()
