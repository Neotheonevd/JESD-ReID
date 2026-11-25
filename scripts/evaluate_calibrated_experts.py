"""Replay a trained expert calibration with the original RGBNT201 CUDA data loader."""
import argparse
from pathlib import Path
import numpy as np
import torch
from expert_camera_offset import calibrated_specific_experts
from train_aggregation_matched import load_benchmark,evaluate


def run(args):
    artifact=torch.load(args.artifact,map_location="cpu",weights_only=True)
    args.seed=artifact["seed"]
    args.code_mode=artifact.get("code_mode","shared")
    runner,_,system,_,test,metric,delta,readout=load_benchmark(args)
    torch.set_float32_matmul_precision("highest")
    if runner.checkpoint_hash(delta)!=artifact["checkpoint"] or runner.checkpoint_hash(readout)!=artifact["readout"]:
        raise ValueError("The checkpoint or retrieval readout differs from the one used for calibration.")
    mix=system.model.coda_head.visual_interaction_gate_logit.sigmoid().item()
    if abs(mix-artifact["gate"])>1e-5:
        raise ValueError("The local fusion gate differs from the fitted model.")
    args.out.mkdir(parents=True,exist_ok=True)
    results={}
    for mode in ("frozen","native","region","both"):
        if mode=="frozen":
            row,queries=evaluate(runner,system,test,metric)
        else:
            with calibrated_specific_experts(system,artifact,mode):
                row,queries=evaluate(runner,system,test,metric)
        np.savez_compressed(args.out/(mode+".npz"),**queries)
        results[mode]=row
    runner.atomic_json(args.out/"result.json",dict(seed=args.seed,gate=mix,scores=results))


def main():
    root = Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=root)
    p.add_argument("--readouts", type=Path, default=root / "PTH/readouts")
    p.add_argument("--config_file", type=Path, help="default: configs/RGBNT201/JESD.yml")
    p.add_argument("--seed", type=int, choices=(1111, 1112, 1113), default=1111)
    p.add_argument("--code-mode", choices=("shared", "independent"), default="shared")
    p.add_argument("--artifact", type=Path, help="overrides the seed and code mode")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    args.artifact = args.artifact or root / "PTH/experts" / f"{args.seed}_{args.code_mode}_relation.pt"
    if not args.artifact.is_file() and args.artifact.resolve().parent == root / "experts":
        args.artifact = root / "PTH/experts" / args.artifact.name
    args.out = args.out or root / "replay" / args.artifact.stem
    run(args)


if __name__ == "__main__":
    main()
