"""Train the aggregation path under a matched expert by offset factorial."""

import argparse
from pathlib import Path
from time import monotonic
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F

from aggregation_factorial import VARIANTS
from appendix_regional_ablation import score
from regional_bn import SEEDS, replay_setup
from sparse_sampling_probe import RoleGridFusion, sparse_forward


ARM = "shared_relation"
INITIAL_LOCAL_MIX = 0.20
PATH_LR = 1e-4
GATE_LR = 1e-3


def descriptor(runner, parts, metric):
    base = ((parts["base"] * metric["base_icc"]) @ metric["rotation"]) * metric["base_shrinkage"]
    specific = parts["specific"] * metric["specific_icc"]
    return runner.embedding({"base": base, "specific": specific}, ("base", "specific"))


@torch.inference_mode()
def evaluate(runner, system, loader, metric):
    system.eval()
    vectors, identities, cameras, paths = [], [], [], []
    for batch in loader:
        views = []
        for identity, camera, kwargs in runner.move_eval(batch, True):
            _, parts = system(**kwargs)
            views.append(parts)
        features = {role: torch.stack([part[role] for part in views]).mean(0) for role in ("base", "specific")}
        vectors.append(descriptor(runner, features, metric))
        identities.extend(identity)
        cameras.extend(camera)
        paths.extend(batch[5])
    results, query = score(torch.cat(vectors), runner.NQ, np.asarray(identities), np.asarray(cameras))
    query.update(path=np.asarray(paths[:runner.NQ]), id=np.asarray(identities[:runner.NQ]))
    return results, query


def train(args, runner, system, loader, metric, use_experts, use_offsets, use_attention):
    head = system.model.coda_head
    head.property_expert_router.residual_scale *= float(use_experts)
    head.deformable_fusion.max_offset *= float(use_offsets)
    head.deformable_experts_enabled = use_attention
    if not use_attention:
        head.property_expert_router = None
    system.requires_grad_(False)
    gate = head.visual_interaction_gate_logit.requires_grad_(True)
    with torch.no_grad():
        gate.copy_(torch.logit(gate.new_tensor(INITIAL_LOCAL_MIX)))
    modules = [head.deformable_fusion] if use_attention else []
    if use_experts:
        modules.append(head.property_expert_router)
    weights = [parameter.requires_grad_(True) for module in modules for parameter in module.parameters()]
    optimizer = torch.optim.AdamW(
        [{"params": weights, "lr": PATH_LR}, {"params": [gate], "lr": GATE_LR, "weight_decay": 0.0}],
        weight_decay=1e-4,
    )
    for epoch in range(1, args.epochs + 1):
        runner.seed_all(args.seed + epoch)
        runner.train_mode(system)
        running, steps, started = 0.0, 0, monotonic()
        for image, ids, camera, view, paths, text in loader:
            targets = ids.cuda(non_blocking=True)
            kwargs = runner.move_batch(image, camera, view, paths, text)
            optimizer.zero_grad(set_to_none=True)
            result, parts = system(label=targets, epoch=epoch + 4, **kwargs)
            full = descriptor(runner, parts, metric)
            loss = runner.batch_hard(full, targets) + .25 * F.cross_entropy(
                result["score"].float(), targets, label_smoothing=.1
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*weights, gate], 5., error_if_nonfinite=True)
            if steps == 0:
                offset_grad = sum(
                    p.grad.norm().item() for p in head.deformable_fusion.offset_conv.parameters()
                    if p.grad is not None
                )
                assert (offset_grad > 0) == use_offsets, (use_offsets, offset_grad)
                if isinstance(head.deformable_fusion, RoleGridFusion):
                    specific_grads = head.deformable_fusion.specific_offset_conv.parameters()
                    has_specific_offset_gradient = any(p.grad is not None and p.grad.norm().item() > 0
                                                       for p in specific_grads)
                    assert has_specific_offset_gradient == use_offsets
                if use_experts:
                    assert any(p.grad is not None and p.grad.norm().item() > 0
                               for p in head.property_expert_router.parameters())
                print(f"epoch={epoch} first offset_grad={offset_grad:.6g} gate_grad={gate.grad.item():.6g}", flush=True)
            optimizer.step()
            running += loss.item()
            steps += 1
        print(f"epoch={epoch} steps={steps} loss={running / steps:.6f} "
              f"gate={gate.sigmoid().item():.5f} seconds={monotonic() - started:.1f}", flush=True)
    return gate.sigmoid().item()


def load_benchmark(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    code_mode=getattr(args,"code_mode","shared")
    if code_mode not in ("shared","independent"):
        raise ValueError(code_mode)
    arm=code_mode+"_relation"
    runner, config, _, delta = replay_setup(args.work.resolve(), args.seed, arm, args.out)
    if getattr(args, "config_file", None) is not None:
        config.config = args.config_file.resolve(strict=True)
    runner.seed_all(args.seed)
    model, result_type, loader, test = runner.configured_model(config)
    head = model.coda_head
    assert head.deformable_experts_enabled
    head.common_funnel = runner.MatchedDecomposition(
        head.common_funnel, result_type, *head.spatial_size,
        mode=code_mode, decoder=config.decoder, predict_weight=config.predict_weight,
    )
    classes = model.classifier_coda.out_features if config.decoded_id_weight else 0
    system = runner.RoleSystem(model, common_classes=classes).cuda()
    state = torch.load(delta, map_location="cpu", weights_only=True)
    incompatible = system.load_state_dict(state, strict=False)
    assert not incompatible.unexpected_keys
    head.common_funnel.initialized = True
    readout = args.readouts / f"{args.seed}_{arm}.pt"
    root = Path(__file__).resolve().parents[1]
    if not readout.is_file() and args.readouts.resolve() == root / "readouts":
        readout = root / "PTH/readouts" / readout.name
    metric = torch.load(readout, weights_only=True, map_location="cuda")
    with torch.no_grad():
        model.bottleneck_coda.running_mean.copy_(metric["bn"]["running_mean"])
        model.bottleneck_coda.running_var.copy_(metric["bn"]["running_var"])
    return runner, config, system, loader, test, metric, delta, readout


def main(args):
    runner, _, system, loader, test, metric, delta, readout = load_benchmark(args)
    if args.role_grids and args.variant == "bypass_token_attention":
        raise ValueError("The standard fusion path does not call deformable sampling")
    if args.role_grids:
        head = system.model.coda_head
        head.deformable_fusion = RoleGridFusion(head.deformable_fusion)
        head.common_funnel.register_forward_hook(head.deformable_fusion.capture_roles)
    if args.sparse_sampling:
        fusion = system.model.coda_head.deformable_fusion
        fusion.forward = MethodType(sparse_forward, fusion)
    args.out.mkdir(parents=True, exist_ok=False)
    experts, offsets, attention = VARIANTS[args.variant]
    gate = train(args, runner, system, loader, metric, experts, offsets, attention)
    torch.set_float32_matmul_precision("highest")
    results, queries = evaluate(runner, system, test, metric)
    np.savez_compressed(args.out / "queries.npz", **queries)
    runner.save_delta({name: parameter for name, parameter in system.named_parameters()
                       if parameter.requires_grad}, args.out / "aggregation.pth")
    record = dict(seed=args.seed, variant=args.variant, epochs=args.epochs,
                  sparse_sampling=args.sparse_sampling,
                  role_grids=args.role_grids,
                  checkpoint_sha256=runner.checkpoint_hash(delta), readout_sha256=runner.checkpoint_hash(readout),
                  initial_local_mix=INITIAL_LOCAL_MIX, path_lr=PATH_LR, gate_lr=GATE_LR, final_local_mix=gate,
                  scores=results)
    runner.atomic_json(args.out / "result.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--readouts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--variant", required=True, choices=tuple(VARIANTS))
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--sparse-sampling", action="store_true")
    sampling.add_argument("--role-grids", action="store_true")
    main(parser.parse_args())
