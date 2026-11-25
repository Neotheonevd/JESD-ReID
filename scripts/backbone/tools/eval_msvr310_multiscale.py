"""MSVR310 multi-scale descriptor audit using direct Euclidean distance only."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import eval_raw_variants as base


def resize_fixed(value, scale):
    if scale == 1.0:
        return value
    height, width = value.shape[-2:]
    resized = F.interpolate(
        value,
        size=(max(1, round(height * scale)), max(1, round(width * scale))),
        mode="bilinear",
        align_corners=False,
    )
    return F.interpolate(resized, size=(height, width), mode="bilinear", align_corners=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    cfg = base.cfg
    cfg.merge_from_file(args.config)
    cfg.merge_from_list(args.opts[1:] if args.opts[:1] == ["--"] else args.opts)
    cfg.TEST.RE_RANKING = "no"
    cfg.TEST.NECK_FEAT = "before"
    cfg.TEST.WEIGHT = args.checkpoint
    cfg.freeze()

    _, _, loader, num_query, num_classes, cameras, views = base.make_dataloader(cfg)
    model = base.make_model(cfg, num_class=num_classes, camera_num=cameras, view_num=views)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    base._temporary_common_gate_override(cfg, model)
    model.cuda().eval()

    captured = {}

    def global_hook(module, inputs, kwargs):
        captured["global"] = torch.cat(
            [kwargs[k] for k in ("rgb_global", "nir_global", "tir_global")], dim=-1
        ).detach()

    def bn_hook(module, inputs, result):
        captured["raw"] = inputs[0].detach()
        captured["bn"] = result.detach()

    hooks = [
        model.coda_head.register_forward_pre_hook(global_hook, with_kwargs=True),
        model.bottleneck_coda.register_forward_hook(bn_hook),
    ]
    recipes = (
        "raw_single",
        "raw_multiscale",
        "raw_multiscale_flip",
        "raw_global_multiscale",
        "raw_global_multiscale_flip",
        "raw_bn_multiscale",
        "raw_bn_multiscale_flip",
    )
    evaluators = {
        name: base.R1_mAP(num_query, feat_norm=True, reranking=False) for name in recipes
    }
    view_specs = tuple((scale, flip) for scale in (0.95, 1.0, 1.05) for flip in (False, True))

    with torch.inference_mode():
        for images, pid, cam, cams, view, paths, text in loader:
            images = {k: v.cuda() for k, v in images.items()}
            kwargs = {
                "text": {k: v.cuda() for k, v in text.items()},
                "cam_label": cams.cuda(),
                "view_label": view.cuda(),
                "img_path": paths,
            }
            features = []
            for scale, flip in view_specs:
                transformed = {
                    k: (resize_fixed(v, scale).flip([3]) if flip else resize_fixed(v, scale))
                    for k, v in images.items()
                }
                model(image=transformed, **kwargs)
                item = {k: F.normalize(v, dim=1).clone() for k, v in captured.items()}
                item["raw_global"] = torch.cat((item["raw"], item["global"]), dim=1) / math.sqrt(2)
                item["raw_bn"] = torch.cat((item["raw"], item["bn"]), dim=1) / math.sqrt(2)
                features.append(item)

            no_flip = features[0::2]
            candidates = {
                "raw_single": features[2]["raw"],
                "raw_multiscale": sum(x["raw"] for x in no_flip) / len(no_flip),
                "raw_multiscale_flip": sum(x["raw"] for x in features) / len(features),
                "raw_global_multiscale": sum(x["raw_global"] for x in no_flip) / len(no_flip),
                "raw_global_multiscale_flip": sum(x["raw_global"] for x in features) / len(features),
                "raw_bn_multiscale": sum(x["raw_bn"] for x in no_flip) / len(no_flip),
                "raw_bn_multiscale_flip": sum(x["raw_bn"] for x in features) / len(features),
            }
            for name, feature in candidates.items():
                evaluators[name].update(({"CODA": feature.cpu()}, pid, cam, view, paths))

    for hook in hooks:
        hook.remove()
    results = []
    for name, evaluator in evaluators.items():
        cmc, mean_ap, *_ = evaluator.compute(["CODA"], ["CODA"])
        results.append({
            "descriptor": name,
            "reranking": False,
            "mAP": float(mean_ap) * 100,
            "R1": float(cmc[0]) * 100,
            "R5": float(cmc[4]) * 100,
            "R10": float(cmc[9]) * 100,
        })
    results.sort(key=lambda x: x["mAP"], reverse=True)
    digest = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    payload = {"checkpoint": args.checkpoint, "checkpoint_sha256": digest, "results": results}
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
