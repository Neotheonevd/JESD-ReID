"""Cross-camera identity retrieval from held-sensor predictions and residuals."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from regional_bn import ARMS, SEEDS, replay_setup


SENSORS = (("RGB", "rgb_text"), ("NI", "ni_text"), ("TI", "ti_text"))
FEATURES = ("joint", "local_mean", "isolated", "observation", "residual", "raw")


def pool_regions(tokens, valid, shape):
    rows, cols = shape
    assert tokens.shape[1] == rows * cols
    feature_parts = tokens.reshape(len(tokens), rows, cols, -1).tensor_split(2, dim=1)
    mask_parts = valid.reshape(len(tokens), rows, cols).tensor_split(2, dim=1)
    return torch.cat(
        [(feat * mask[..., None]).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)[:, None]
         for feat, mask in zip(feature_parts, mask_parts)], dim=1)


def ap_and_rank1(similarity, ids, cameras):
    order = np.argsort(-similarity, axis=1, kind="stable")
    matches = ids[order] == ids[:, None]
    eligible = ~(matches & (cameras[order] == cameras[:, None]))
    matches &= eligible
    assert matches.any(1).all(), "Every query must have a cross-camera positive"
    ap = (matches * matches.cumsum(1) / eligible.cumsum(1).clip(min=1)).sum(1)
    ap /= matches.sum(1)
    first = eligible.argmax(1)
    return ap, matches[np.arange(len(ids)), first]


def same_camera_donors(ids, cameras, seed):
    rng = np.random.default_rng(seed)
    donors = np.empty(len(ids), dtype=np.int64)
    for i, (pid, camera) in enumerate(zip(ids, cameras)):
        candidates = np.flatnonzero((cameras == camera) & (ids != pid))
        assert len(candidates)
        donors[i] = rng.choice(candidates)
    return donors


def paired_interval(delta, ids):
    groups = np.unique(ids)
    rng = np.random.default_rng(121872)
    counts = rng.multinomial(len(groups), [1 / len(groups)] * len(groups), 5000)
    sums = np.stack([delta[ids == label].sum(0) for label in groups])
    totals = np.array([(ids == label).sum() for label in groups])
    simulated = (counts @ sums) / (counts @ totals).reshape(-1, *([1] * (sums.ndim - 1)))
    return np.quantile(100 * simulated, (.025, .975), axis=0).tolist()


@torch.inference_mode()
def extract(runner, system, loader):
    from data.datasets.bases import tokenize
    from components import ridge_codes

    system.eval()
    funnel = system.model.coda_head.common_funnel
    names = funnel.core.MODALITIES
    empty = tokenize("", tokenizer=loader.dataset.tokenizer).cuda()
    d = funnel.core._dictionaries().float()
    context = {}
    hook = funnel.register_forward_pre_hook(
        lambda module, args, kwargs: context.update(kwargs), with_kwargs=True)
    banks = {f: [] for f in FEATURES}
    errors = []
    labels, cameras, paths_seen = [], [], []

    def observations(available, kwargs):
        x, t = dict(kwargs["image"]), dict(kwargs["text"])
        for i, (image_key, caption_key) in enumerate(SENSORS):
            if i not in available:
                x[image_key] = torch.zeros_like(x[image_key])
                t[caption_key] = empty.expand_as(t[caption_key])
        context.clear()
        system.model(**dict(kwargs, image=x, text=t))
        tokens = [context[n + "_tokens"] for n in names]
        masks = [v.ne(0).any(-1) for v in tokens]
        values = {i: funnel.observe(tokens[i], masks[i], context[names[i] + "_text_global"], i)
                  for i in available}
        template = values[available[0]].float()
        y = torch.stack([values[i].float() if i in values else torch.zeros_like(template)
                         for i in range(3)], dim=1)
        return y, tokens, masks

    try:
        for batch in loader:
            ids, cams, kwargs = next(runner.move_eval(batch, False))
            paths_seen.extend(batch[5])
            start = len(labels)
            labels.extend(ids)
            cameras.extend(cams)
            if start >= runner.NQ:
                continue
            count = min(len(ids), runner.NQ - start)
            batch_features = {f: [] for f in FEATURES}
            err_per_sensor = []
            for m in range(3):
                sources = tuple(i for i in range(3) if i != m)
                y, _, _ = observations(sources, kwargs)
                available = torch.zeros(len(y), 3, device=y.device, dtype=torch.bool)
                available[:, sources] = True
                joint = ridge_codes(y, d, available, funnel.core.ridge, "shared")[:, 0] @ d[m]
                local = ridge_codes(y, d, available, funnel.core.ridge, "independent")
                mean = local[:, sources].mean(1) @ d[m]
                y_target, x, valid = observations((m,), kwargs)
                # Regional decoder queries are position parameters shared across samples.
                pos = funnel.position[None].expand(len(y), -1, -1)
                decoded = funnel._decode(pos, joint).masked_fill(~valid[m][..., None], 0)
                values = (joint.flatten(1), mean.flatten(1), y_target[:, m].flatten(1),
                          y_target[:, m].mean(1), pool_regions(x[m] - decoded, valid[m], funnel.shape),
                          pool_regions(x[m], valid[m], funnel.shape))
                for f, v in zip(FEATURES, values):
                    batch_features[f].append(F.normalize(v[:count].float(), dim=1).cpu())
                err_per_sensor.append(torch.stack(((joint-y_target[:, m]).square().mean((1, 2)),
                                                   (mean-y_target[:, m]).square().mean((1, 2))), 1)[:count].cpu())
            for f in FEATURES:
                banks[f].append(torch.stack(batch_features[f], 1))
            errors.append(torch.stack(err_per_sensor, 1))
            if len(errors) in (1, 5, 10, 15):
                print(f"Held-sensor extraction: {min(len(labels), runner.NQ)}/{runner.NQ}", flush=True)
    finally:
        hook.remove()
    n = runner.NQ
    assert len(labels) == 2*n and paths_seen[:n] == paths_seen[n:]
    np.testing.assert_array_equal(labels[:n], labels[n:])
    np.testing.assert_array_equal(cameras[:n], cameras[n:])
    return {f: torch.cat(v) for f, v in banks.items()}, torch.cat(errors), np.asarray(labels[:n]), np.asarray(cameras[:n])


def evaluate_bank(banks, errors, ids, cameras, hard):
    records = {"id": ids, "camera": cameras, "anchor_hard": hard, "slot_mse": errors.numpy()}
    cross_camera = cameras[:, None] != cameras[None, :]
    positive = cross_camera & (ids[:, None] == ids[None, :])
    negative = cross_camera & (ids[:, None] != ids[None, :])
    summary = {}
    for m, sensor in enumerate(("RGB", "NIR", "TIR")):
        v = {f: banks[f][:, m] for f in FEATURES}
        similarity = {f: (v[f] @ v[f].T).numpy() for f in FEATURES}
        donors = same_camera_donors(ids, cameras, 121872+m)
        scores = {
            "joint_to_observed": (v["joint"] @ v["isolated"].T).numpy(),
            "local_mean_to_observed": (v["local_mean"] @ v["isolated"].T).numpy(),
            "isolated_to_observed": similarity["isolated"],
            "common_only": similarity["joint"],
        }
        for weight in (.125, .5):
            suffix = "1to8" if weight == .125 else "1to1"
            for role, block in (
                ("residual", similarity["residual"]),
                ("raw", similarity["raw"]),
                ("slots", similarity["observation"]),
                ("wrong_id_residual", similarity["residual"][donors]),
            ):
                scores[f"common_plus_{role}_{suffix}"] = similarity["joint"] + weight*block
        base_ap, base_r1 = ap_and_rank1(scores["common_only"], ids, cameras)
        rows = {}
        for key, sim in scores.items():
            ap, r1 = ap_and_rank1(sim, ids, cameras)
            records[sensor+"_"+key+"_ap"] = ap
            records[sensor+"_"+key+"_rank1"] = r1
            rows[key] = {"mAP": 100*ap.mean(), "rank1": 100*r1.mean(),
                         "anchor_hard_mAP": 100*ap[hard].mean()}
            if key.startswith("common_plus_"):
                rows[key].update(delta_mAP=100*(ap-base_ap).mean(),
                                 delta_CI95=paired_interval(ap-base_ap, ids),
                                 rescued_rank1=int((~base_r1 & r1).sum()),
                                 spoiled_rank1=int((base_r1 & ~r1).sum()))
        joint, mean = (records[sensor+"_"+k+"_ap"] for k in ("joint_to_observed", "local_mean_to_observed"))
        distributions = {}
        for role, pairwise in (
            ("joint_to_observed", scores["joint_to_observed"]),
            ("local_mean_to_observed", scores["local_mean_to_observed"]),
            ("residual", similarity["residual"]),
            ("raw", similarity["raw"]),
        ):
            pos = (pairwise * positive).sum(1) / positive.sum(1)
            neg = (pairwise * negative).sum(1) / negative.sum(1)
            records[sensor+"_"+role+"_positive_cosine"] = pos
            records[sensor+"_"+role+"_negative_cosine"] = neg
            distributions[role] = dict(positive=pos.mean(), negative=neg.mean(),
                                       separation=(pos-neg).mean())
        summary[sensor] = dict(results=rows, joint_minus_mean_CI95=paired_interval(joint-mean, ids),
                               matched_slot_MSE=errors[:, m].mean(0).tolist(),
                               cross_camera_cosine=distributions)
    return summary, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    args = parser.parse_args()
    runner, opts, _, delta = replay_setup(args.work, args.seed, args.arm, args.out)

    def evaluate(system, test, flip, hard, query_file):
        banks, errors, ids, cameras = extract(runner, system, test)
        assert len(np.unique(ids)) == 30 and len(hard) == len(ids)
        result, records = evaluate_bank(banks, errors, ids, cameras, np.asarray(hard))
        runner.atomic_json(args.out / "held_sensor.json", {
            "seed": args.seed, "arm": args.arm, "n_queries": len(ids), "n_ids": 30,
            "checkpoint_sha256": runner.checkpoint_hash(delta),
            "protocol": "Original view, frozen regional endpoint, zeroed held-out image and empty held-out caption before encoding; camera metadata retained; direct ranking, no reranking",
            "results": result,
        })
        np.savez_compressed(args.out / "held_sensor_queries.npz", **records)
        return {"base_specific": {"note": "No deployment score is measured by this diagnostic."}}

    with patch.object(runner, "evaluate", evaluate):
        runner.main(opts)


if __name__ == "__main__":
    main()
