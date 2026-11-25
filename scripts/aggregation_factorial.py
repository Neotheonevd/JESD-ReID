"""Replay a paired expert × sampling intervention on the RGBNT201 benchmark checkpoints."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from regional_bn import SEEDS, replay_setup


ARM = "shared_relation"
VARIANTS = {
    "fixed": (False, False, True),
    "experts": (True, False, True),
    "offsets": (False, True, True),
    "full": (True, True, True),
    "bypass_token_attention": (False, False, False),
}


@torch.inference_mode()
def collect(runner, system, loader):
    model = system.model
    head = model.coda_head
    router = head.property_expert_router
    fusion = head.deformable_fusion
    scale, max_offset = router.residual_scale, fusion.max_offset
    assert head.deformable_experts_enabled and scale > 0 and max_offset > 0
    extract = model._extract_backbone_features
    cache = []
    audit = False
    ratios = defaultdict(list)
    displacements = []

    def cache_backbone(*inputs, **kwargs):
        if not cache:
            cache.append(extract(*inputs, **kwargs))
        return cache[0]

    def expert_activity(_, inputs, kwargs, output):
        if not audit:
            return
        original = kwargs["original"]
        for modality, tokens in original.items():
            before = tokens.float().flatten(1)
            correction = output.tokens[modality].float().flatten(1) - before
            ratios[modality].append((correction.norm(dim=1) / before.norm(dim=1).clamp_min(1e-12)).cpu())

    def offset_activity(_, inputs, output):
        if not audit:
            return
        height, width = output.shape[-2:]
        field = output.float().tanh() * max_offset
        y = torch.linspace(-1, 1, height, device=output.device)[None, :, None]
        x = torch.linspace(-1, 1, width, device=output.device)[None, None, :]
        dy = ((y + field[:, 0]).clamp(-1, 1) - y) * ((height - 1) / 2)
        dx = ((x + field[:, 1]).clamp(-1, 1) - x) * ((width - 1) / 2)
        displacements.append(torch.hypot(dx, dy).flatten().cpu())

    blocks = {key: defaultdict(list) for key in VARIANTS}
    ids, cameras, paths = [], [], []
    with ExitStack() as stack:
        stack.callback(router.register_forward_hook(expert_activity, with_kwargs=True).remove)
        stack.callback(fusion.offset_conv.register_forward_hook(offset_activity).remove)
        stack.enter_context(patch.object(model, "_extract_backbone_features", cache_backbone))
        for index, batch in enumerate(loader):
            views = {key: defaultdict(list) for key in VARIANTS}
            for identity, camera, kwargs in runner.move_eval(batch, True):
                cache.clear()
                for name, (use_experts, use_offsets, use_attention) in VARIANTS.items():
                    audit = name == "full"
                    with (
                        patch.object(router, "residual_scale", scale if use_experts else 0.0),
                        patch.object(fusion, "max_offset", max_offset if use_offsets else 0.0),
                        patch.object(head, "deformable_experts_enabled", use_attention),
                    ):
                        _, features = system(**kwargs)
                    for role in ("base", "specific"):
                        views[name][role].append(features[role])
            for name in VARIANTS:
                for role, features in views[name].items():
                    blocks[name][role].append(torch.stack(features).mean(0))
            ids.extend(identity)
            cameras.extend(camera)
            paths.extend(batch[5])
            if index % 20 == 0:
                print(f"Processed {index + 1}/{len(loader)} batches", flush=True)
    offsets = torch.cat(displacements)
    activity = {
        "relative_expert_norm": {modality: torch.cat(values).mean().item()
                                 for modality, values in ratios.items()},
        "mean_displacement_tokens": offsets.mean().item(),
        "p95_displacement_tokens": offsets.quantile(.95).item(),
        "local_readout_gate": head.visual_interaction_gate_logit.sigmoid().item(),
    }
    return ({name: {role: torch.cat(values) for role, values in entry.items()}
             for name, entry in blocks.items()}, np.asarray(ids), np.asarray(cameras),
            np.asarray(paths), activity)


def trial(work, readouts, seed, out):
    name = f"{seed}_{ARM}"
    runner, opts, _, delta = replay_setup(work, seed, ARM, out)
    readout = readouts / f"{name}.pt"
    manifest = json.loads((readouts / "replay.json").read_text())[name]
    assert runner.checkpoint_hash(readout) == manifest["artifact_sha256"]
    assert runner.checkpoint_hash(delta) == manifest["training_delta_sha256"]

    @torch.inference_mode()
    def evaluate(system, test, flip, hard_mask, query_file):
        assert flip
        system.eval()
        metric = torch.load(readout, weights_only=True, map_location="cuda")
        neck = system.model.bottleneck_coda
        neck.running_mean.copy_(metric["bn"]["running_mean"])
        neck.running_var.copy_(metric["bn"]["running_var"])
        features, ids, cameras, paths, activity = collect(runner, system, test)
        n = runner.NQ
        assert len(ids) == len(paths) == 2 * n and len(np.unique(paths[:n])) == n
        torch.set_float32_matmul_precision("highest")
        record = {"id": ids[:n], "camera": cameras[:n], "path": paths[:n], "hard": hard_mask}
        scores = {}
        for name, blocks in features.items():
            base = ((blocks["base"] * metric["base_icc"]) @ metric["rotation"]) * metric["base_shrinkage"]
            specific = blocks["specific"] * metric["specific_icc"]
            vector = runner.embedding({"base": base, "specific": specific}, ("base", "specific"))
            scores[name] = runner.score(vector[:n], vector[n:], ids, cameras, hard_mask,
                                        record=record, key=name)
        discrepancy = abs(scores["full"]["mAP"] - manifest["replay_mAP"])
        if discrepancy >= .01:
            raise RuntimeError(f"Full benchmark replay differs from its archived mAP by {discrepancy:.6f} pp")
        np.savez_compressed(query_file, **record)
        runner.atomic_json(out / "factorial.json", {
            "seed": seed, "scores": scores, "activity": activity,
            "readout_sha256": manifest["artifact_sha256"],
            "checkpoint_sha256": manifest["training_delta_sha256"],
        })
        return {"base_specific": scores["full"]}

    with patch.object(runner, "evaluate", evaluate):
        runner.main(opts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--readouts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    trial(args.work.resolve(), args.readouts.resolve(), args.seed, args.out.resolve())


if __name__ == "__main__":
    main()
