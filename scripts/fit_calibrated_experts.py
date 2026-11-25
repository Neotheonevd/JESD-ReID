"""Fit specific-expert corrections using clean RGBNT201 training triplets."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from expert_camera_offset import SpecificOffsetStudy, SENSORS, fit_context, fit_offsets, fit_paired_context
from train_aggregation_matched import load_benchmark


@torch.inference_mode()
def fit(args):
    runner, _, system, _, _, _, delta, readout = load_benchmark(args)
    from config import cfg
    from data import make_dataloader

    _, clean, *_ = make_dataloader(cfg)
    by_id_camera = defaultdict(list)
    for index, row in enumerate(clean.dataset.dataset):
        by_id_camera[int(row[1]), int(row[2])].append(index)
    rng = np.random.default_rng(20261125)
    selected = []
    for key in sorted(by_id_camera):
        entries = by_id_camera[key]
        selected.extend(rng.choice(entries, min(4, len(entries)), replace=False).tolist())

    study = SpecificOffsetStudy(system.eval())
    raw, hidden, ids, cams = [], [], [], []
    torch.set_float32_matmul_precision("highest")
    with ExitStack() as hooks:
        study.install(hooks)
        for start in range(0, len(selected), 4):
            batch = clean.collate_fn([clean.dataset[i] for i in selected[start:start+4]])
            identity, camera, kwargs = next(runner.move_eval(batch, False))
            system(**kwargs)
            raw.append(torch.stack([study.raw[i] for i in range(3)], 1).cpu())
            hidden.append(torch.stack([study.design[i] for i in range(3)], 1).cpu())
            ids.extend(int(i) for i in identity)
            cams.extend(int(c) for c in camera)
    raw, hidden = torch.cat(raw), torch.cat(hidden)
    ids, cams = torch.tensor(ids), torch.tensor(cams)
    if len(ids) != 888 or ids.unique().numel() != 171:
        raise ValueError("The training split or sampling protocol differs from the verified RGBNT201 run.")
    if args.objective=="paired":
        beta,context=fit_paired_context(hidden,raw,ids,cams)
    else:
        scaled = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        beta=fit_offsets(scaled.double(), ids, cams).float()
        context=[fit_context(hidden[:, i], cams) for i in range(3)]
    artifact = dict(version=1, seed=args.seed, code_mode=args.code_mode, sensors=list(SENSORS),
                    shape=list(system.shape), gate=system.model.coda_head.visual_interaction_gate_logit.sigmoid().item(),
                    checkpoint=runner.checkpoint_hash(delta), readout=runner.checkpoint_hash(readout),
                    objective=args.objective,beta=beta,context=context,
                    fit_triplets=len(ids), fit_identities=ids.unique().numel())
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / (args.objective+"_calibration.pt")
    torch.save(artifact, output.with_suffix(".part"))
    output.with_suffix(".part").replace(output)


def main(default_objective="paired"):
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=root)
    p.add_argument("--readouts", type=Path, default=root / "PTH/readouts")
    p.add_argument("--config_file", type=Path, help="default: configs/RGBNT201/JESD.yml")
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, choices=(1111, 1112, 1113), default=1111)
    p.add_argument("--code-mode", choices=("shared", "independent"), default="shared")
    p.add_argument("--objective", choices=("context","paired"), default=default_objective)
    args = p.parse_args()
    args.out = args.out or root / "refit" / f"{args.seed}_{args.code_mode}"
    fit(args)


if __name__ == "__main__":
    main(default_objective="context")
