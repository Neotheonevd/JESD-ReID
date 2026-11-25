"""Run paired code and transport controls on the fixed RGBNT201 protocol."""
import argparse
from collections import defaultdict
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

reference_path = Path(__file__).resolve().parent.parent / "jesd_rewrite_20261116"
if reference_path.is_dir():
    sys.path.insert(0, str(reference_path))

from components import MatchedDecomposition, RoleSystem, WEIGHTS, cross_modal_identity, embedding
from train_roles import batch_hard, move_batch, report, save_delta, seed_all, train_mode


ARMS = ("shared_off", "independent_off", "shared_feature", "shared_relation", "independent_relation")
MODALITIES = ("RGB", "NIR", "TIR")
NQ = 836


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def checkpoint_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def move_eval(batch, flip):
    image, ids, cameras, cam, view, paths, text = batch
    kwargs = move_batch(image, cam, view, paths, text)
    yield ids, cameras, kwargs
    if flip:
        kwargs = dict(kwargs, image={k: v.flip(-1) for k, v in kwargs["image"].items()})
        yield ids, cameras, kwargs


def query_scores(query, gallery, ids, cams):
    order = torch.cdist(query.float(), gallery.float()).argsort(dim=-1).cpu().numpy()
    gallery_ids, gallery_cams = ids[NQ:][order], cams[NQ:][order]
    matches = gallery_ids == ids[:NQ, None]
    keep = ~(matches & (gallery_cams == cams[:NQ, None]))
    matches &= keep
    cum_matches = matches.cumsum(axis=1)
    cum_keep = keep.cumsum(axis=1)
    positives = matches.sum(1)
    per_query = (cum_matches / np.maximum(cum_keep, 1) * matches).sum(1) / np.maximum(positives, 1)
    per_query[positives == 0] = np.nan
    rank1 = np.take_along_axis(matches, keep.argmax(1)[:, None], 1).ravel()
    return per_query, rank1


def score(query, gallery, ids, cams, hard, *, record=None, key=None):
    per_query, rank1 = query_scores(query, gallery, ids, cams)
    if record is not None:
        record[key + "_ap"] = per_query
        record[key + "_rank1"] = rank1
    valid = np.isfinite(per_query)
    return {"mAP": 100 * float(np.nanmean(per_query)),
            "Rank1": 100 * float(rank1[valid].mean()),
            "anchor_hard_mAP": 100 * float(np.nanmean(per_query[hard])),
            "anchor_hard_Rank1": 100 * float(rank1[hard & valid].mean())}


@torch.inference_mode()
def frozen_anchor(model, loader, flip):
    captured = []
    handle = model.bottleneck_coda.register_forward_hook(
        lambda _, args, b: captured.append(torch.cat([F.normalize(t.float(), dim=-1)
                                                       for t in (args[0], b)], dim=-1))
    )
    vectors, ids, cams = [], [], []
    try:
        for batch in loader:
            captured.clear()
            for identity, camera, kwargs in move_eval(batch, flip):
                model(**kwargs)
            vectors.append(F.normalize(torch.stack(captured).mean(0), dim=-1))
            ids.extend(identity)
            cams.extend(camera)
    finally:
        handle.remove()
    vectors = torch.cat(vectors)
    identity, camera = np.asarray(ids), np.asarray(cams)
    assert len(identity) == 2 * NQ
    ap, rank1 = query_scores(vectors[:NQ], vectors[NQ:], identity, camera)
    valid = np.flatnonzero(np.isfinite(ap))
    n = int(len(valid) * .3)
    hard = np.zeros(NQ, dtype=bool)
    hard[valid[np.argsort(ap[valid], kind="stable")[:n]]] = True
    return hard, score(vectors[:NQ], vectors[NQ:], identity, camera, hard)


@torch.inference_mode()
def evaluate(system, loader, flip, hard, query_file):
    system.eval()
    system.model.coda_head.common_funnel.probe = True
    collected, ids, cams = defaultdict(list), [], []
    try:
        for batch in loader:
            views = defaultdict(list)
            for identity, camera, kwargs in move_eval(batch, flip):
                _, features = system(**kwargs)
                for key, value in dict(features, joint=system.common_modal,
                                       single=system.probe_common).items():
                    views[key].append(value)
            for key, value in views.items():
                collected[key].append(torch.stack(value).mean(0))
            ids.extend(identity)
            cams.extend(camera)
    finally:
        system.model.coda_head.common_funnel.probe = False
    built = {k: torch.cat(v) for k, v in collected.items()}
    identity, camera = np.asarray(ids), np.asarray(cams)
    assert len(identity) == 2 * NQ
    result = {}
    records = {"id": identity[:NQ], "camera": camera[:NQ], "hard": hard}
    for key, roles in {
        "fused": ("base", "common", "specific"), "base": ("base",),
        "common": ("common",), "specific": ("specific",),
        "base_specific": ("base", "specific"), "base_common": ("base", "common"),
    }.items():
        desc = embedding(built, roles)
        result[key] = score(desc[:NQ], desc[NQ:], identity, camera, hard,
                            record=records, key=key)
    for protocol in ("joint", "single"):
        modal = F.normalize(built[protocol], dim=-1)
        dispatch = {}
        for m, n in permutations(range(len(MODALITIES)), 2):
            key = f"{MODALITIES[m]}_to_{MODALITIES[n]}"
            dispatch[key] = score(modal[:NQ, m], modal[NQ:, n], identity, camera, hard,
                                  record=records, key=f"{protocol}_{key}")
        result[f"common_cross_{protocol}"] = {
            "mean": {key: float(np.mean([value[key] for value in dispatch.values()]))
                     for key in dispatch[next(iter(dispatch))]},
            "pairs": dispatch,
        }
    np.savez_compressed(query_file, **records)
    return result


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "config", "initial", "data", "clip", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS[:4])
    parser.add_argument("--decoder", choices=("mha", "cosine", "regional"), default="regional")
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--ot-weight", type=float, default=.10)
    parser.add_argument("--shared-id-weight", type=float, default=.20)
    parser.add_argument("--predict-weight", type=float, default=0.)
    parser.add_argument("--decoded-id-weight", type=float, default=0.)
    parser.add_argument("--contrastive-ot", action="store_true")
    parser.add_argument("--readout", choices=("all", "specific"), default="all")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--single-only", action="store_true")
    parser.add_argument("--delta", type=Path)
    return parser.parse_args()


def configured_model(args):
    os.environ["JESD_PROFILE_FLOPS"] = "0"
    os.environ["JESD_CODE_MODE"] = "shared"
    sys.path.insert(0, str(args.source.resolve()))
    from config import cfg
    from data import make_dataloader
    from modeling import make_model
    from modeling.coda.common_funnel import CommonFunnelOutput

    cfg.merge_from_file(str(args.config))
    cfg.DATASETS.ROOT_DIR = str(args.data.resolve())
    cfg.MODEL.PRETRAIN_PATH_T = str(args.clip.resolve())
    cfg.MODEL.FINETUNE_PATH = ""
    cfg.SOLVER.IMS_PER_BATCH = args.batch
    cfg.DATALOADER.NUM_WORKERS = args.workers
    cfg.freeze()
    train, _, test, nq, nc, cam, view = make_dataloader(cfg)
    if nq != NQ:
        raise RuntimeError(f"RGBNT201 expects {NQ} queries, found {nq}")
    model = make_model(cfg, num_class=nc, camera_num=cam, view_num=view)
    base = torch.load(args.initial, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(base, strict=True)
    del base
    model.float().cuda().eval()
    head = model.coda_head
    head.specific_ot = None
    with torch.no_grad():
        if cfg.CODA.COMMON_RETRIEVAL_TEST_GATE >= 0:
            model.common_retrieval_gate.copy_(torch.logit(model.common_retrieval_gate.new_tensor(
                cfg.CODA.COMMON_RETRIEVAL_TEST_GATE), eps=1e-8))
        gate = getattr(cfg.CODA, "GLOBAL_RESIDUAL_TEST_GATE", -1)
        if gate >= 0 and getattr(model, "global_residual_enabled", False):
            model.global_residual_gate.copy_(torch.logit(model.global_residual_gate.new_tensor(gate), eps=1e-8))
    return model, CommonFunnelOutput, train, test


def train_arm(args, arm, system, loader):
    common, adapter, path, classifier = {}, {}, {}, {}
    for name, p in system.named_parameters():
        if name.startswith("model.coda_head.common_funnel"):
            common[name] = p
        elif name.startswith("specific_adapter"):
            adapter[name] = p
        elif name.startswith("decoded_classifier"):
            classifier[name] = p
        elif name.startswith(("model.coda_head.property_expert_router",
                              "model.coda_head.deformable_fusion",
                              "model.coda_head.visual_interaction_gate_logit")):
            path[name] = p
        p.requires_grad_(name in (common | adapter | path | classifier))
    trainable = common | adapter | path | classifier
    optimizer = torch.optim.AdamW([{"params": common.values(), "lr": 5e-5},
                                   {"params": adapter.values(), "lr": 3e-4},
                                   {"params": path.values(), "lr": 1e-5},
                                   {"params": classifier.values(), "lr": 1e-3}], weight_decay=1e-4)
    mode = arm.split("_")[1]
    retrieval_roles = ("base", "common", "specific") if args.readout == "all" else ("base", "specific")
    calibration = None
    for epoch in range(1, args.epochs + 1):
        seed_all(args.seed + epoch)
        train_mode(system)
        running = defaultdict(float)
        started = monotonic()
        for step, (image, ids, camera, view, paths, text) in enumerate(loader, 1):
            target = ids.cuda(non_blocking=True)
            kwargs = move_batch(image, camera, view, paths, text)
            optimizer.zero_grad(set_to_none=True)
            output, parts = system(label=target, epoch=epoch + 4, **kwargs)
            fused = batch_hard(embedding(parts, retrieval_roles), target)
            common_id = cross_modal_identity(system.common_modal, target, kwargs["cam_label"])
            specific_id = batch_hard(parts["specific"], target)
            ce = .25 * F.cross_entropy(output["score"].float(), target, label_smoothing=.1)
            fit_and_legacy = sum(output["aux_losses"].values())
            base_loss = fused + ce + fit_and_legacy + args.shared_id_weight * common_id + .25 * specific_id
            if args.decoded_id_weight:
                classified = system.decoded_id_loss(target)
                base_loss = base_loss + args.decoded_id_weight * classified
                running["decoded_classification"] += float(classified.detach())
            if mode != "off":
                negative_indices = None
                if args.contrastive_ot:
                    with torch.no_grad():
                        base = parts["base"].detach()
                        different = target[:, None] != target[None, :]
                        similarity = (base @ base.T).masked_fill(~different, -torch.inf)
                        negative_indices = similarity.argmax(dim=1), different.any(dim=1)
                ot, diagnostics = system.ot(system.specific, system.originals, system.masks, mode,
                                            negatives=negative_indices)
                if calibration is None:
                    calibration = float((.10 / ot.detach().clamp_min(1e-7)).clamp(.25, 6.))
                    report({"arm": arm, "ot_cost_scale": calibration, "raw_cost_first": float(ot.detach())})
                ot_scaled = args.ot_weight * calibration * ot
                loss = base_loss + ot_scaled
                if step == 1 or step % 30 == 0:
                    p = system.specific_adapter[-1].weight
                    ot_grad = torch.autograd.grad(ot_scaled, p, retain_graph=True)[0].norm()
                    task_grad = torch.autograd.grad(base_loss, p, retain_graph=True)[0].norm()
                    running["ot_grad_norm_sum"] += float(ot_grad)
                    running["task_grad_norm_sum"] += float(task_grad)
                    running["gradient_checks"] += 1
                running["ot"] += float(ot_scaled.detach())
                for key, value in diagnostics.items():
                    running[key] += float(value.detach())
            else:
                loss = base_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{arm}: epoch {epoch}, step {step}")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(trainable.values(), 5., error_if_nonfinite=True)
            optimizer.step()
            for key, value in {"loss": loss, "retrieval": fused, "common_id": common_id,
                               "specific_id": specific_id, "gradient": grad}.items():
                running[key] += float(value.detach())
            if step == 1 or step % 30 == 0:
                report({"arm": arm, "epoch": epoch, "step": step, "loss": float(loss.detach()),
                        "elapsed": monotonic() - started})
            if args.max_steps and step >= args.max_steps:
                break
        n_grad = int(running.pop("gradient_checks", 0))
        record = {key: value / (n_grad if key.endswith("_grad_norm_sum") else step)
                  for key, value in running.items()}
        report({"arm": arm, "epoch": epoch, "steps": step, "averages": record,
                "elapsed": monotonic() - started})
    return trainable


def main(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    seed_all(args.seed)
    model, result_type, train, test = configured_model(args)
    reference = model.coda_head.common_funnel
    parameters = {k: v for k, v in model.named_parameters()
                  if k.startswith(("coda_head.common_funnel.", "coda_head.property_expert_router",
                                   "coda_head.deformable_fusion", "coda_head.visual_interaction_gate_logit"))}
    original = {k: v.detach().cpu().clone() for k, v in parameters.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    flip = not args.single_only
    hard, baseline = frozen_anchor(model, test, flip)
    report({"frozen_anchor": baseline, "hard_queries": int(hard.sum())})
    manifest = {"checkpoint_sha256": checkpoint_hash(args.initial),
                "protocol": "RGBNT201 official split, same-camera same-ID exclusion, no reranking",
                "flip": flip, "weights": WEIGHTS, "frozen_anchor": baseline, "hard_queries": int(hard.sum()),
                "source_hashes": {p.name: checkpoint_hash(p) for p in
                                  (Path(__file__), Path(__file__).with_name("transport.py"),
                                   Path(__file__).with_name("components.py"))}}
    manifest["config"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    atomic_json(args.out / "manifest.json", manifest)
    results = {}
    for arm in args.arms:
        with torch.no_grad():
            for key, param in parameters.items():
                param.copy_(original[key])
        seed_all(args.seed)
        head = model.coda_head
        head.common_funnel = MatchedDecomposition(reference, result_type, *head.spatial_size,
                                                  mode=arm.split("_")[0], decoder=args.decoder,
                                                  predict_weight=args.predict_weight)
        identity_classes = model.classifier_coda.out_features if args.decoded_id_weight else 0
        system = RoleSystem(model, common_classes=identity_classes).cuda()
        if args.delta:
            if len(args.arms) != 1:
                raise ValueError("Specify one arm when replaying a checkpoint delta.")
            delta = torch.load(args.delta, map_location="cpu", weights_only=True)
            incompatible = system.load_state_dict(delta, strict=False)
            if incompatible.unexpected_keys:
                raise ValueError(f"Incompatible delta: {incompatible.unexpected_keys}")
            head.common_funnel.initialized = True
        else:
            trainable = train_arm(args, arm, system, train)
            save_delta(trainable, args.out / f"{arm}.pth")
        results[arm] = evaluate(system, test, flip, hard, args.out / f"{arm}_queries.npz")
        deployment = "fused" if args.readout == "all" else "base_specific"
        results[arm]["deployment"] = results[arm][deployment]
        atomic_json(args.out / "results.json", results)
        report({"arm": arm, "results": results[arm]})
        system.neck_hook.remove()
        system.role_hook.remove()
    (args.out / "completed").touch()


if __name__ == "__main__":
    main(arguments())

