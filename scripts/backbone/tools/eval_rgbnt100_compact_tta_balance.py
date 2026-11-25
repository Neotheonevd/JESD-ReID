"""Reported RGBNT100 raw-descriptor TTA and separate diagnostic probes.

The script evaluates only direct Euclidean retrieval.  It never uses
reranking, query expansion, gallery neighbours, pseudo labels, or test-time
adaptation.  BN recalibration uses the clean training loader only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import types

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
import torch.nn.functional as F


def forbidden(*args, **kwargs):
    raise RuntimeError("reranking is forbidden in this evaluator")


guard = types.ModuleType("utils.reranking")
guard.re_ranking = forbidden
sys.modules["utils.reranking"] = guard

from config import cfg
from data import make_dataloader
from modeling import make_model
from modeling.coda.token_selection import TokenSelection
from engine.processor import _temporary_common_gate_override
from utils.metrics import R1_mAP_eval


_original_token_selection_forward = TokenSelection.forward


def _all_tokens_when_selection_disabled(
    self, rgb_patches, nir_patches, tir_patches,
    rgb_global, nir_global, tir_global,
):
    if self.k1 <= 0:
        return rgb_patches, nir_patches, tir_patches
    return _original_token_selection_forward(
        self, rgb_patches, nir_patches, tir_patches,
        rgb_global, nir_global, tir_global,
    )


TokenSelection.forward = _all_tokens_when_selection_disabled


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def l2(value):
    return F.normalize(value.float(), dim=1)


def resize_fixed(value, scale):
    """Mild scale perturbation while retaining the model's fixed token grid."""
    if scale == 1.0:
        return value
    height, width = value.shape[-2:]
    new_h, new_w = round(height * scale), round(width * scale)
    resized = F.interpolate(
        value, size=(new_h, new_w), mode="bilinear", align_corners=False
    )
    if scale > 1.0:
        top = (new_h - height) // 2
        left = (new_w - width) // 2
        return resized[..., top:top + height, left:left + width]
    pad_h, pad_w = height - new_h, width - new_w
    return F.pad(
        resized,
        (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2),
        value=0.0,
    )


def load_checkpoint_state(model, num_classes, state):
    """Strictly load standard or historical checkpoints with auxiliary heads."""
    state = state.get("state_dict", state)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    if any(key.startswith("global_aux_bottleneck.") for key in state):
        model.global_aux_bottleneck = torch.nn.BatchNorm1d(1536)
        model.global_aux_bottleneck.bias.requires_grad_(False)
    if any(key.startswith("global_aux_classifier.") for key in state):
        model.global_aux_classifier = torch.nn.Linear(1536, num_classes, bias=False)
    model.load_state_dict(state, strict=True)


def reported_result(results):
    """Select the declared protocol, independently of diagnostic scores."""
    matches = [
        row for row in results
        if row["state"] == "original_bn"
        and row["descriptor"] == "raw_multiscale_flip"
    ]
    if len(matches) != 1:
        raise ValueError("Expected one original_bn/raw_multiscale_flip result")
    return matches[0]


def recalibrate_bn(model, loader):
    """Recompute BN statistics using deterministic, clean training images only."""
    model.eval()
    batch_norms = []
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
            module.momentum = None
            module.train()
            batch_norms.append(module)
    with torch.inference_mode():
        for image, _, _, cams, view, paths, text in loader:
            model(
                image={key: value.cuda(non_blocking=True) for key, value in image.items()},
                text={key: value.cuda(non_blocking=True) for key, value in text.items()},
                cam_label=cams.cuda(non_blocking=True),
                view_label=view.cuda(non_blocking=True),
                img_path=paths,
            )
    model.eval()
    return len(batch_norms)


def evaluate(model, loader, num_query, label):
    capture = {}

    def final_hook(module, inputs, result):
        capture["raw"] = l2(inputs[0].detach())
        capture["bn"] = l2(result.detach())

    hook = model.bottleneck_coda.register_forward_hook(final_hook)
    # Raw/BN mixtures are diagnostic; the reported descriptor uses raw only.
    ratios = (float(cfg.TEST.RAW_BN_RATIO),)
    names = [f"raw_bn_ratio_{ratio:g}_multiscale_flip" for ratio in ratios]
    names += [
        "raw_bn_equal_noflip",
        "raw_bn_equal_multiscale_flip",
        "raw_multiscale_flip",
        "bn_multiscale_flip",
    ]
    evaluators = {
        name: R1_mAP_eval(num_query, feat_norm=True, reranking=False)
        for name in names
    }
    view_specs = (
        (1.0, False), (1.0, True),
        (0.95, False), (0.95, True),
        (1.05, False), (1.05, True),
    )

    model.eval()
    with torch.inference_mode():
        for image, pid, cam, cams, view, paths, text in loader:
            images = {key: value.cuda(non_blocking=True) for key, value in image.items()}
            kwargs = {
                "text": {key: value.cuda(non_blocking=True) for key, value in text.items()},
                "cam_label": cams.cuda(non_blocking=True),
                "view_label": view.cuda(non_blocking=True),
                "img_path": paths,
            }
            features = []
            for scale, flip in view_specs:
                transformed = {
                    key: resize_fixed(value, scale).flip([3]) if flip
                    else resize_fixed(value, scale)
                    for key, value in images.items()
                }
                model(image=transformed, **kwargs)
                features.append({key: value.clone() for key, value in capture.items()})

            for ratio in ratios:
                feature = sum(
                    torch.cat((item["raw"] * ratio, item["bn"]), dim=1)
                    for item in features
                ) / len(features)
                evaluators[f"raw_bn_ratio_{ratio:g}_multiscale_flip"].update(
                    ({"CODA": feature.cpu()}, pid, cam, paths)
                )

            equal = lambda item: torch.cat((item["raw"], item["bn"]), dim=1)
            candidates = {
                "raw_bn_equal_noflip": equal(features[0]),
                "raw_bn_equal_multiscale_flip": sum(map(equal, features)) / len(features),
                "raw_multiscale_flip": sum(item["raw"] for item in features) / len(features),
                "bn_multiscale_flip": sum(item["bn"] for item in features) / len(features),
            }
            for name, feature in candidates.items():
                evaluators[name].update(({"CODA": feature.cpu()}, pid, cam, paths))

    hook.remove()
    results = []
    for name, evaluator in evaluators.items():
        cmc, mean_ap, *_ = evaluator.compute(["CODA"], ["CODA"])
        results.append({
            "state": label,
            "descriptor": name,
            "mAP": float(mean_ap) * 100,
            "R1": float(cmc[0]) * 100,
            "R5": float(cmc[4]) * 100,
            "R10": float(cmc[9]) * 100,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bn-checkpoint")
    parser.add_argument("--skip-bn-recalibration", action="store_true")
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)

    cfg.merge_from_file(args.config)
    cfg.merge_from_list(args.opts[1:] if args.opts[:1] == ["--"] else args.opts)
    cfg.TEST.RE_RANKING = "no"
    cfg.TEST.NECK_FEAT = "before"
    cfg.TEST.WEIGHT = args.checkpoint
    cfg.freeze()
    if cfg.DATASETS.NAMES != "RGBNT100":
        raise ValueError(f"Expected RGBNT100, got {cfg.DATASETS.NAMES}")

    _, train_clean, test_loader, num_query, num_classes, cameras, views = make_dataloader(cfg)
    model = make_model(cfg, num_class=num_classes, camera_num=cameras, view_num=views)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    load_checkpoint_state(model, num_classes, state)
    _temporary_common_gate_override(cfg, model)
    model.cuda().eval()

    original = evaluate(model, test_loader, num_query, "original_bn")
    if args.skip_bn_recalibration:
        bn_count = 0
        recalibrated = []
    else:
        bn_count = recalibrate_bn(model, train_clean)
        recalibrated = evaluate(model, test_loader, num_query, "train_recalibrated_bn")

    payload = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": digest(args.checkpoint),
        "reported_result": reported_result(original),
        "protocol": {
            "reported_descriptor": "raw_multiscale_flip",
            "reported_bn_state": "original_bn",
            "distance": "direct_euclidean",
            "reranking": False,
            "query_expansion": False,
            "gallery_neighbors": False,
            "test_time_adaptation": False,
            "bn_recalibration_source": "clean training split only",
            "multiscale_views": "fixed-size center scale 0.95/1.0/1.05, each original+flip",
            "diagnostic_raw_bn_ratio": float(cfg.TEST.RAW_BN_RATIO),
        },
        "bn_modules_recalibrated": bn_count,
        "results": original + recalibrated,
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.bn_checkpoint:
        torch.save(model.state_dict(), args.bn_checkpoint)
        payload["bn_checkpoint"] = str(Path(args.bn_checkpoint).resolve())
        payload["bn_checkpoint_sha256"] = digest(args.bn_checkpoint)
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
