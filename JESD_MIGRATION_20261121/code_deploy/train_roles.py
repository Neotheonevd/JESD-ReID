"""Train matched JESD retrieval arms on RGBNT201 with a fixed pretrained encoder."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from decomposition import SharedSpatialDecomposition, SpatialSlotDecomposition

MODALITIES = ("rgb", "nir", "tir")
WEIGHTS = {"base": 0.90, "common": 0.04, "specific": 0.06}
ORIGINAL_ARMS = ("legacy", "joint", "rewrite", "rewrite_aux")
ARMS = ORIGINAL_ARMS + ("cosine", "regional")
TRAINABLE = (
    "coda_head.common_funnel.",
    "coda_head.property_expert_router.",
    "coda_head.deformable_fusion.",
    "coda_head.visual_interaction_gate_logit",
)


class RoleReadout(nn.Module):
    """Pool valid spatial tokens and keep the retrieval role distances explicit."""

    def __init__(self, model, *, spatial_common=False):
        super().__init__()
        self.model = model
        self.roles = None
        self.processed = None
        self.spatial_common = spatial_common
        self.funnel_hook = None
        self.use_decomposition(model.coda_head.common_funnel)
        model.bottleneck_coda.register_forward_hook(self.capture_neck)

    def use_decomposition(self, decomposition):
        if self.funnel_hook is not None:
            self.funnel_hook.remove()
        self.model.coda_head.common_funnel = decomposition
        self.funnel_hook = decomposition.register_forward_hook(
            self.capture_roles, with_kwargs=True
        )

    def capture_neck(self, _module, inputs, output):
        self.neck = tuple(F.normalize(value.float(), dim=1) for value in (inputs[0], output))

    def capture_roles(self, _module, _inputs, kwargs, output):
        self.roles = []
        common, specific, spatial = [], [], []
        for name in MODALITIES:
            original = kwargs[f"{name}_tokens"].float()
            reconstructed = output.common_reconstruction[name]
            residual = output.specific_residual[name]
            self.roles.append((original, reconstructed, residual))
            valid = original.abs().sum(-1, keepdim=True).ne(0)
            common.append(self.pool(reconstructed, valid))
            rows, cols = self.model.coda_head.spatial_size
            grid = (residual.shape[0], rows, cols, residual.shape[-1])
            residual_parts = residual.reshape(grid).chunk(2, dim=1)
            mask_parts = valid.reshape(grid[:-1] + (1,)).chunk(2, dim=1)
            specific.extend(
                self.pool(part.flatten(1, 2), mask.flatten(1, 2))
                for part, mask in zip(residual_parts, mask_parts)
            )
            if self.spatial_common:
                center = (reconstructed.float() * valid).sum(1, keepdim=True)
                center = center / valid.sum(1, keepdim=True).clamp_min(1)
                local = (reconstructed.float() - center).reshape(grid)
                spatial.extend(
                    self.pool(part.flatten(1, 2), mask.flatten(1, 2))
                    for part, mask in zip(local.chunk(2, dim=1), mask_parts)
                )
        common_vector = torch.cat(common, dim=1) / math.sqrt(len(common))
        if spatial:
            spatial_vector = torch.cat(spatial, dim=1) / math.sqrt(len(spatial))
            common_vector = torch.cat((math.sqrt(.8) * common_vector,
                                       math.sqrt(.2) * spatial_vector), dim=1)
        self.processed = (
            common_vector,
            torch.cat(specific, dim=1) / math.sqrt(len(specific)),
        )

    @staticmethod
    def pool(tokens, mask):
        pooled = (tokens.float() * mask).sum(1) / mask.sum(1).clamp_min(1)
        return F.normalize(pooled, dim=1, eps=1e-6)

    def forward(self, **kwargs):
        output = self.model(**kwargs)
        common, specific = self.processed
        return output, dict(zip(("pre_bn", "post_bn", "common", "specific"),
                                (*self.neck, common, specific)))

    def measures(self, loss=None):
        result = defaultdict(float)
        if loss is not None:
            tensors = [x for _, common, residual in self.roles for x in (common, residual)]
            gradients = torch.autograd.grad(loss, tensors, retain_graph=True, allow_unused=True)
        with torch.no_grad():
            for i, (original, common, residual) in enumerate(self.roles):
                name = MODALITIES[i]
                energy = original.square().sum().clamp_min(1e-12)
                result[f"{name}/residual_over_input_rms"] = float(
                    (residual.float().square().sum() / energy).sqrt()
                )
                result[f"{name}/common_over_input_rms"] = float(
                    (common.float().square().sum() / energy).sqrt()
                )
                invalid = original.abs().sum(-1).eq(0)
                result[f"{name}/masked_residual_max"] = float(
                    (residual.float().abs() * invalid.unsqueeze(-1)).max()
                )
                norms = original.norm(dim=-1) * common.float().norm(dim=-1)
                result[f"{name}/input_common_cos"] = float(
                    ((original * common.float()).sum(-1) / norms.clamp_min(1e-12))
                    .sum() / (~invalid).sum().clamp_min(1)
                )
                if loss is not None:
                    for kind, value in zip(("common", "specific"), gradients[2*i:2*i+2]):
                        result[f"{name}/{kind}_retrieval_grad_rms"] = (
                            float(value.float().square().mean().sqrt()) if value is not None else 0.
                        )
        return result


def descriptor(parts, roles):
    blocks = {
        "base": F.normalize(torch.cat((parts["pre_bn"], parts["post_bn"]), dim=1), dim=1),
        "common": F.normalize(parts["common"], dim=1, eps=1e-6),
        "specific": F.normalize(parts["specific"], dim=1, eps=1e-6),
    }
    denominator = sum(WEIGHTS[k] for k in roles)
    return torch.cat(
        [math.sqrt(WEIGHTS[k] / denominator) * blocks[k] for k in roles], dim=1
    )


def batch_hard(feature, labels):
    distance = torch.cdist(feature.float(), feature.float())
    same = labels[:, None].eq(labels[None])
    eye = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    positive = same & ~eye
    valid = positive.any(1) & (~same).any(1)
    hardest_positive = distance.masked_fill(~positive, -torch.inf).max(1).values
    hardest_negative = distance.masked_fill(same, torch.inf).min(1).values
    margin = (hardest_positive - hardest_negative + 0.30).masked_fill(~valid, 0)
    # A smooth margin preserves signal when warm-start embeddings already meet it.
    return (0.10 * F.softplus(margin / 0.10) * valid).sum() / valid.sum().clamp_min(1)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def move_batch(image, camera, view, paths, text):
    return dict(
        image={key: value.cuda(non_blocking=True) for key, value in image.items()},
        text={key: value.cuda(non_blocking=True) for key, value in text.items()},
        cam_label=camera.cuda(non_blocking=True),
        view_label=view.cuda(non_blocking=True),
        img_path=paths,
    )


def report(value):
    print(json.dumps(value), flush=True)


@torch.inference_mode()
def evaluate(system, loader, nq, eval_func, *, flip):
    system.eval()
    collected, pids, cams = defaultdict(list), [], []
    for image, ids, cam, camera, view, paths, text in loader:
        kwargs = move_batch(image, camera, view, paths, text)
        _, parts = system(**kwargs)
        if flip:
            kwargs["image"] = {k: v.flip(-1) for k, v in kwargs["image"].items()}
            _, flipped = system(**kwargs)
            parts = {key: (value + flipped[key]) / 2 for key, value in parts.items()}
        for key, value in parts.items():
            collected[key].append(value.cpu())
        pids.extend(ids)
        cams.extend(cam)
    parts = {key: torch.cat(value).cuda() for key, value in collected.items()}
    pids, cams = np.asarray(pids), np.asarray(cams)
    if (len(pids), nq) != (1672, 836):
        raise RuntimeError(f"Unexpected RGBNT201 split size {(len(pids), nq)}")
    metrics = {}
    for name, roles in {
        "base": ("base",), "common": ("common",), "specific": ("specific",),
        "base_common": ("base", "common"), "base_specific": ("base", "specific"),
        "fused": ("base", "common", "specific"),
    }.items():
        embedding = descriptor(parts, roles)
        distance = torch.cdist(embedding[:nq], embedding[nq:]).cpu().numpy()
        cmc, mean_ap = eval_func(distance, pids[:nq], pids[nq:], cams[:nq], cams[nq:])
        metrics[name] = {"mAP": 100 * float(mean_ap), "Rank1": 100 * float(cmc[0])}
    return metrics


def train_mode(system):
    # The frozen CLIP and all pretrained BN statistics stay in evaluation mode.
    # Three control gates take the deployment values during training as well.
    system.eval()
    system.model.training = True
    head = system.model.coda_head
    head.training = False


def save_delta(trainable, destination):
    state = {name: parameter.detach().cpu() for name, parameter in trainable.items()}
    temporary = destination.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(destination)


def make_decomposition(model, reference, result_type, arm):
    shape = model.coda_head.spatial_size
    if arm in ("cosine", "regional"):
        return SpatialSlotDecomposition(reference, result_type, *shape,
                                        regional=arm == "regional")
    if arm.startswith("rewrite"):
        return SharedSpatialDecomposition(reference, result_type, *shape)
    return reference


def run(args):
    os.environ["JESD_CODE_MODE"] = "shared"
    os.environ["JESD_PROFILE_FLOPS"] = "0"
    sys.path.insert(0, str(args.source.resolve()))
    from config import cfg
    from data import make_dataloader
    from modeling import make_model
    from modeling.coda.common_funnel import CommonFunnelOutput
    from utils.metrics import eval_func

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    seed_all(args.seed)
    cfg.merge_from_file(str(args.config))
    cfg.SOLVER.IMS_PER_BATCH = args.batch
    cfg.DATALOADER.NUM_WORKERS = args.workers
    cfg.MODEL.FINETUNE_PATH = ""
    cfg.freeze()
    train, _, test, nq, nc, cam, view = make_dataloader(cfg)
    model = make_model(cfg, num_class=nc, camera_num=cam, view_num=view)
    initial = torch.load(args.initial, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(initial, strict=True)
    del initial
    model.cuda().float().eval()
    if cfg.CODA.COMMON_RETRIEVAL_TEST_GATE >= 0:
        with torch.no_grad():
            probability = model.common_retrieval_gate.new_tensor(cfg.CODA.COMMON_RETRIEVAL_TEST_GATE)
            model.common_retrieval_gate.copy_(torch.logit(probability, eps=1e-8))
    if getattr(cfg.CODA, "GLOBAL_RESIDUAL_TEST_GATE", -1.) >= 0 and model.global_residual_enabled:
        with torch.no_grad():
            probability = model.global_residual_gate.new_tensor(cfg.CODA.GLOBAL_RESIDUAL_TEST_GATE)
            model.global_residual_gate.copy_(torch.logit(probability, eps=1e-8))
    trainable = {}
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(TRAINABLE))
        if parameter.requires_grad:
            trainable[name] = parameter
    start = {name: p.detach().cpu().clone() for name, p in trainable.items()}
    system = RoleReadout(model, spatial_common=args.spatial_common)
    reference_funnel = model.coda_head.common_funnel
    args.out.mkdir(parents=True, exist_ok=False)
    primary = "single" if args.single_only else "flip"
    manifest = {
        "scope": "retrain JESD and fusion from recovered rank-2 weights",
        "primary": primary,
        "role_weights": WEIGHTS, "trainable_tensors": list(trainable),
        "trainable_count": sum(p.numel() for p in trainable.values()),
        "configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "checkpoint_sha256": hashlib.file_digest(args.initial.open("rb"), "sha256").hexdigest(),
        "source_sha256": hashlib.file_digest(Path(__file__).open("rb"), "sha256").hexdigest(),
        "rewrite_sha256": hashlib.file_digest(
            Path(__file__).with_name("decomposition.py").open("rb"), "sha256"
        ).hexdigest(),
        "loss": "0.25 ID CE + normalized smooth batch-hard triplet + unchanged old auxiliary losses"
                " + 0.25 residual-only smooth batch-hard triplet in rewrite_aux",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    report({"manifest": manifest["configuration"], "n_trainable": manifest["trainable_count"]})
    results = {}
    for arm in args.arms:
        with torch.no_grad():
            for name, parameter in trainable.items():
                parameter.copy_(start[name])
        funnel = make_decomposition(model, reference_funnel, CommonFunnelOutput, arm)
        system.use_decomposition(funnel)
        arm_parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
        optimizer = torch.optim.AdamW(arm_parameters.values(), lr=args.lr, weight_decay=1e-4)
        roles = ("base",) if arm == "legacy" else ("base", "common", "specific")
        for epoch in range(1, args.epochs + 1):
            seed_all(args.seed + epoch)
            train_mode(system)
            measurements = defaultdict(float)
            started = time.monotonic()
            running = torch.zeros(3, device="cuda")
            for step, (image, ids, camera, view, paths, text) in enumerate(train, 1):
                labels = ids.cuda(non_blocking=True)
                kwargs = move_batch(image, camera, view, paths, text)
                optimizer.zero_grad(set_to_none=True)
                output, parts = system(label=labels, epoch=epoch + 4, **kwargs)
                retrieval = batch_hard(descriptor(parts, roles), labels)
                class_loss = 0.25 * F.cross_entropy(output["score"].float(), labels, label_smoothing=0.1)
                auxiliary = sum(output["aux_losses"].values())
                if arm == "rewrite_aux":
                    auxiliary = auxiliary + 0.25 * batch_hard(descriptor(parts, ("specific",)), labels)
                loss = retrieval + class_loss + auxiliary
                if not loss.isfinite().item():
                    raise FloatingPointError(f"{arm} epoch={epoch} step={step} nonfinite")
                diagnose = step == 1 or step % 25 == 0
                if diagnose:
                    measurements_now = system.measures(retrieval)
                    for key, value in measurements_now.items():
                        measurements[key] += value
                    measurements["samples"] += 1
                loss.backward()
                gradient = nn.utils.clip_grad_norm_(arm_parameters.values(), 5., error_if_nonfinite=True)
                optimizer.step()
                running += torch.stack([retrieval, class_loss, auxiliary]).detach()
                if step == 1 or step % 25 == 0:
                    report({"arm": arm, "epoch": epoch, "step": step, "loss": float(loss.detach()),
                            "gradient_norm": float(gradient), "time_s": time.monotonic() - started})
                if args.max_steps and step >= args.max_steps:
                    break
            report({"arm": arm, "epoch": epoch, "steps": step, "losses": (running / step).tolist(),
                    "time_s": time.monotonic() - started,
                    "diagnostics": {k: v / measurements["samples"] for k, v in measurements.items()
                                    if k != "samples"}})
        save_delta(arm_parameters, args.out / f"{arm}.pth")
        results[arm] = {"single": evaluate(system, test, nq, eval_func, flip=False)}
        if not args.single_only:
            results[arm]["flip"] = evaluate(system, test, nq, eval_func, flip=True)
        report({"arm": arm, "results": results[arm]})
        (args.out / "results.json").write_text(json.dumps(results, indent=2))
    (args.out / "completed").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "config", "initial", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ORIGINAL_ARMS)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--single-only", action="store_true")
    parser.add_argument("--spatial-common", action="store_true")
    run(parser.parse_args())

