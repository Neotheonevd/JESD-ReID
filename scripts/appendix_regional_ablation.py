"""Replay branch-only and missing-image diagnostics with the benchmark checkpoints."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from regional_bn import SEEDS, replay_setup


ARM = "shared_relation"
STREAMS = ("RGB", "NI", "TI")
MISSING = {
    "full": "",
    "nir_tir": "r",
    "rgb_tir": "n",
    "rgb_nir": "t",
    "tir": "rn",
    "nir": "rt",
    "rgb": "nt",
}


@torch.inference_mode()
def collect(runner, system, loader):
    model = system.model
    assert str(model.miss_type).lower() in {"none", "nothing", ""}
    extract = model._extract_backbone_features
    funnel = model.coda_head.common_funnel
    captured = []
    blocks = {name: {"base": [], "specific": []} for name in MISSING}
    common, ids, cameras, paths = [], [], [], []

    def capture_slots(_, inputs, output):
        modal = F.normalize(output.modal_common_descriptors.float(), dim=-1)
        captured.append(F.normalize(modal.flatten(1), dim=-1))

    handle = funnel.register_forward_hook(capture_slots)
    try:
        for index, batch in enumerate(loader):
            views = {name: {"base": [], "specific": []} for name in MISSING}
            slots = []
            for identity, camera, kwargs in runner.move_eval(batch, True):
                arguments = {key: kwargs[key] for key in ("image", "text", "cam_label", "view_label")}
                arguments["label"] = None
                present = extract(**arguments)
                image = arguments["image"]
                absent = extract(**dict(arguments, image=dict(image, **{
                    name: torch.zeros_like(image[name]) for name in STREAMS
                })))
                assert len(present) == len(absent) == 9
                for name, missing in MISSING.items():
                    state = tuple(absent[i] if "rnt"[i % 3] in missing else value
                                  for i, value in enumerate(present))
                    if index == 0 and missing:
                        with patch.object(model, "miss_type", missing):
                            direct = extract(**arguments)
                        for cached, native in zip(state, direct):
                            torch.testing.assert_close(cached, native, atol=1e-6, rtol=2e-6)
                    captured.clear()
                    with patch.object(model, "_extract_backbone_features", return_value=state):
                        _, features = system(**kwargs)
                    for role in ("base", "specific"):
                        views[name][role].append(features[role])
                    if name == "full":
                        assert len(captured) == 1
                        slots.append(captured[0])
            common.append(torch.stack(slots).mean(0))
            for name, entry in views.items():
                for role, values in entry.items():
                    blocks[name][role].append(torch.stack(values).mean(0))
            ids.extend(identity)
            cameras.extend(camera)
            paths.extend(batch[5])
            if index % 20 == 0:
                print(f"Processed {index + 1}/{len(loader)} batches", flush=True)
    finally:
        handle.remove()
    return (
        {name: {role: torch.cat(values) for role, values in entry.items()} for name, entry in blocks.items()},
        torch.cat(common), np.asarray(ids), np.asarray(cameras), np.asarray(paths),
    )


def score(vector, n, ids, cameras):
    order = torch.cdist(vector[:n].float(), vector[n:].float()).argsort(dim=1).cpu().numpy()
    targets = ids[n:][order] == ids[:n, None]
    keep = ~(targets & (cameras[n:][order] == cameras[:n, None]))
    matches = targets & keep
    position = keep.cumsum(axis=1)
    assert matches.any(axis=1).all()
    ap = ((matches.cumsum(axis=1) / position.clip(min=1)) * matches).sum(1) / matches.sum(1)
    ranks = {f"Rank{k}": (matches & (position <= k)).any(axis=1) for k in (1, 5, 10)}
    return ({"mAP": 100 * ap.mean(), **{key: 100 * value.mean() for key, value in ranks.items()}},
            {"ap": ap, **ranks})


def trial(work, readouts, seed, out):
    runner, opts, _, delta = replay_setup(work, seed, ARM, out)
    tag = f"{seed}_{ARM}"
    readout = readouts / f"{tag}.pt"
    manifest = json.loads((readouts / "replay.json").read_text())[tag]
    assert runner.checkpoint_hash(readout) == manifest["artifact_sha256"]
    assert runner.checkpoint_hash(delta) == manifest["training_delta_sha256"]

    @torch.inference_mode()
    def evaluate(system, test, flip, hard, query_file):
        assert flip
        system.eval()
        metric = torch.load(readout, weights_only=True, map_location="cuda")
        neck = system.model.bottleneck_coda
        neck.running_mean.copy_(metric["bn"]["running_mean"])
        neck.running_var.copy_(metric["bn"]["running_var"])
        features, common, ids, cameras, paths = collect(runner, system, test)
        n = runner.NQ
        assert len(ids) == len(paths) == 2 * n and len(np.unique(paths[:n])) == n
        torch.set_float32_matmul_precision("highest")
        scores = {}
        record = {"id": ids[:n], "camera": cameras[:n], "path": paths[:n]}
        for name, entry in features.items():
            base = ((entry["base"] * metric["base_icc"]) @ metric["rotation"]) * metric["base_shrinkage"]
            specific = entry["specific"] * metric["specific_icc"]
            descriptor = runner.embedding({"base": base, "specific": specific}, ("base", "specific"))
            scores[name], detail = score(descriptor, n, ids, cameras)
            record.update({f"{name}_{key}": value for key, value in detail.items()})
        for name, descriptor in (
            ("common_only", common),
            ("specific_only", features["full"]["specific"] * metric["specific_icc"]),
        ):
            scores[name], detail = score(F.normalize(descriptor, dim=1), n, ids, cameras)
            record.update({f"{name}_{key}": value for key, value in detail.items()})
        assert abs(scores["full"]["mAP"] - manifest["replay_mAP"]) < .01
        assert abs(scores["full"]["Rank1"] - manifest["replay_Rank1"]) < .01
        np.savez_compressed(query_file, **record)
        runner.atomic_json(out / "appendix_ablation.json", {
            "seed": seed, "scores": scores, "readout_sha256": manifest["artifact_sha256"],
            "checkpoint_sha256": manifest["training_delta_sha256"],
            "matched_native_missing_masks_on_first_batch": True,
        })
        return {"base_specific": scores["full"]}

    with patch.object(runner, "evaluate", evaluate):
        runner.main(opts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--readouts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    trial(args.work.resolve(), args.readouts.resolve(), args.seed, args.out.resolve())
