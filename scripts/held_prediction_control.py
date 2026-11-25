"""Predict isolated sensor observations from the two visible image/caption streams."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from held_sensor_retrieval import SENSORS, ap_and_rank1
from train_aggregation_matched import load_benchmark
from camera_matched_probe import camera_matched_identity_gap


def joint_map(dictionaries, held, ridge):
    visible = [i for i in range(3) if i != held]
    source = torch.cat([dictionaries[i] for i in visible], dim=1)
    eye = torch.eye(source.shape[0], device=source.device, dtype=source.dtype)
    encoder = torch.linalg.solve(source @ source.T + ridge * eye, source).T
    return encoder, encoder @ dictionaries[held]


def target_dictionary_ceiling(centered_target, centered_prediction, dictionary):
    """Target-only diagnostic for squared error, in the affine span allowed to the predictor."""
    # SVD avoids instability if the learned sensor dictionary has nearly redundant rows.
    _,s,vh=torch.linalg.svd(dictionary.double().cpu(),full_matrices=False)
    basis=vh[s>s.max()*max(dictionary.shape)*torch.finfo(s.dtype).eps].float()
    projected=(centered_target@basis.T)@basis
    outside=(centered_target-projected).square().mean((1,2))
    inside=(projected-centered_prediction).square().mean((1,2))
    actual=(centered_target-centered_prediction).square().mean((1,2))
    torch.testing.assert_close(outside+inside,actual,atol=1e-6,rtol=3e-5)
    return dict(span_rank=len(basis),affine_oracle_mse=float(outside.mean()),
                variance_in_dictionary=float(1-outside.mean()/centered_target.square().mean()),
                in_span_prediction_mse=float(inside.mean()),
                outside_share_of_affine_joint_error=float(outside.mean()/actual.mean()))


def fit_maps(gram, cross, count, rank, encoder, penalty=1e-3):
    # Ridge penalty in units of the average marginal second moment.
    # No intercept for any predictor, matching the paper's joint linear map.
    scaled = gram / count
    xy = cross / count
    reg = penalty * scaled.trace() / scaled.shape[0]
    chol = torch.linalg.cholesky(scaled + reg * torch.eye(len(gram), device=gram.device, dtype=gram.dtype))
    whitened = torch.linalg.solve_triangular(chol, xy, upper=False)
    u, s, vh = torch.linalg.svd(whitened, full_matrices=False)
    low_rank = torch.linalg.solve_triangular(chol.T, (u[:, :rank] * s[:rank]) @ vh[:rank], upper=True)
    latent_gram = encoder.T @ scaled @ encoder
    latent_reg = penalty * latent_gram.trace() / rank
    decoder = torch.linalg.solve(latent_gram + latent_reg * torch.eye(rank, device=gram.device, dtype=gram.dtype),
                                 encoder.T @ xy)
    return low_rank, encoder @ decoder


def select_penalties(gram, cross, count, val_gram, val_cross, val_count, rank, encoder):
    """Select each learned control's penalty on training identities excluded from its fit."""
    assert 0 < val_count < count
    losses = [[], []]
    candidates = (1e-4, 1e-3, 1e-2, .1, 1., 10.)
    for lam in candidates:
        maps = fit_maps(gram-val_gram, cross-val_cross, count-val_count, rank, encoder, lam)
        for scores, w in zip(losses, maps):
            # The squared-target term is common to all candidates.
            scores.append(float((w*(val_gram@w-2*val_cross)).sum()/val_count))
    return [candidates[int(np.argmin(scores))] for scores in losses]


def affine_controls(gram, cross, xsum, ysum, n, vg, vc, vsx, vsy, nv, rank, encoder):
    """Fit competing low-rank maps with the same per-slot intercept allowance as JESD."""
    xfit,yfit=(xsum-vsx)/(n-nv),(ysum-vsy)/(n-nv)
    gfit=gram-vg-(n-nv)*(xfit.T@xfit)
    cfit=cross-vc-(n-nv)*(xfit.T@yfit)
    # Validation rows are centered using the inner fit's means.
    gv=vg-vsx.T@xfit-xfit.T@vsx+nv*(xfit.T@xfit)
    cv=vc-vsx.T@yfit-xfit.T@vsy+nv*(xfit.T@yfit)
    slots=xsum.shape[0]
    lam=select_penalties(gfit+gv,cfit+cv,n*slots,gv,cv,nv*slots,rank,encoder)
    xm,ym=xsum/n,ysum/n
    centered_gram=gram-n*(xm.T@xm)
    centered_cross=cross-n*(xm.T@ym)
    direct,_=fit_maps(centered_gram,centered_cross,n*slots,rank,encoder,lam[0])
    _,latent=fit_maps(centered_gram,centered_cross,n*slots,rank,encoder,lam[1])
    return (direct,ym-xm@direct),(latent,ym-xm@latent),lam


@torch.inference_mode()
def run(args, benchmark=load_benchmark):
    runner, _, system, _, test, _, delta, _ = benchmark(args)
    from data.datasets.bases import tokenize
    from config import cfg
    from data import make_dataloader
    from components import ridge_codes

    _, clean, _, _, _, _, _ = make_dataloader(cfg)
    system.eval()
    torch.set_float32_matmul_precision("highest")
    f = system.model.coda_head.common_funnel
    d = f.core._dictionaries().double()
    rank, width = d.shape[1:]
    visible = [i for i in range(3) if i != args.held]
    encoder, joint = joint_map(d, args.held, f.core.ridge)
    empty = tokenize("", tokenizer=clean.dataset.tokenizer).to(d.device)
    context = {}
    hook = f.register_forward_pre_hook(lambda _, a, kw: context.update(kw), with_kwargs=True)

    def observe(kwargs, sensors):
        imgs, text = dict(kwargs["image"]), dict(kwargs["text"])
        for i, (key, caption) in enumerate(SENSORS):
            if i not in sensors:
                imgs[key] = torch.zeros_like(imgs[key])
                text[caption] = empty.expand_as(text[caption])
        context.clear()
        system.model(**dict(kwargs, image=imgs, text=text))
        vals = []
        for i in sensors:
            name = f.core.MODALITIES[i]
            tokens = context[name + "_tokens"]
            vals.append(f.observe(tokens, tokens.ne(0).any(-1), context[name + "_text_global"], i))
        return vals

    gram = d.new_zeros((2 * width, 2 * width))
    cross = d.new_zeros((2 * width, width))
    val_gram, val_cross = torch.zeros_like(gram), torch.zeros_like(cross)
    physical_ids = sorted({Path(row[0][0]).name.split("_")[0] for row in clean.dataset.dataset})
    assert len(physical_ids) == 171
    val_ids = set(np.random.default_rng(20261124).choice(physical_ids, 34, replace=False))
    val_count = 0
    vsx = vsy = None
    train_ids, train_keys, count = set(), set(), 0
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        for i, batch in enumerate(clean):
            ids, _, kwargs = next(runner.move_eval(batch, False))
            src = observe(kwargs, visible)
            target = observe(kwargs, [args.held])[0]
            x = torch.cat(src, -1).flatten(0, 1).double()
            y = target.flatten(0, 1).double()
            gram.addmm_(x.T, x)
            cross.addmm_(x.T, y)
            val = torch.tensor([Path(p).name.split("_")[0] in val_ids for p in batch[5]], device=x.device)
            if val.any():
                xx = x.unflatten(0, (len(val),-1))[val].flatten(0,1)
                yy = y.unflatten(0, (len(val),-1))[val].flatten(0,1)
                val_gram.addmm_(xx.T,xx)
                val_cross.addmm_(xx.T,yy)
                val_count += len(xx)
                if vsx is None:
                    vsx=torch.zeros_like(torch.cat(src,-1)[0],dtype=torch.float64)
                    vsy=torch.zeros_like(target[0],dtype=torch.float64)
                vsx+=torch.cat(src,-1)[val].double().sum(0)
                vsy+=target[val].double().sum(0)
            count += len(x)
            train_ids.update(map(int, ids))
            train_keys.update(batch[5])
            if i == 0:
                # Compare against the deployed solver on precisely these observations.
                obs = torch.zeros((len(target), 3, *target.shape[1:]), device=d.device)
                obs[:, visible] = torch.stack(src, dim=1).float()
                mask = torch.zeros(len(target), 3, device=d.device, dtype=torch.bool)
                mask[:, visible] = True
                reference = ridge_codes(obs, d, mask, f.core.ridge, "shared")[:, 0] @ d[args.held].float()
                torch.testing.assert_close((x @ joint).reshape_as(target).float(), reference, atol=8e-4, rtol=2e-3)
                ysum = target.double().sum(0)
                xsum = torch.cat(src,-1).double().sum(0)
            else:
                ysum += target.double().sum(0)
                xsum += torch.cat(src,-1).double().sum(0)
            if i == 0 or (i + 1) % 25 == 0:
                print(f"Training observations: {len(train_keys)}/{len(clean.dataset)}", flush=True)
        assert len(train_keys) == len(clean.dataset) == 3951 and len(train_ids) == 171
        train_mean = (ysum / len(train_keys)).float()
        direct_lam, latent_lam = select_penalties(gram,cross,count,val_gram,val_cross,val_count,rank,encoder)
        low_rank, _ = fit_maps(gram,cross,count,rank,encoder,direct_lam)
        _, latent = fit_maps(gram,cross,count,rank,encoder,latent_lam)
        means_offset = train_mean - (xsum / len(train_keys) @ joint).float()
        fa,fb,affine_lam=affine_controls(gram,cross,xsum,ysum,len(train_keys),val_gram,val_cross,
                                         vsx,vsy,val_count//len(xsum),rank,encoder)
        methods = {"joint": (joint.float(),0.), "joint_train_mean_calibrated": (joint.float(),means_offset),
                   "direct_rank_matched": (low_rank.float(),0.), "refit_target_dictionary": (latent.float(),0.),
                   "direct_affine":tuple(a.float() for a in fa),"refit_affine":tuple(a.float() for a in fb)}
        predictions = {name: [] for name in methods}
        targets, ids, cams, paths = [], [], [], []
        for batch in test:
            remaining = runner.NQ - len(paths)
            if remaining <= 0:
                break
            labels, cameras, kwargs = next(runner.move_eval(batch, False))
            x = torch.cat(observe(kwargs, visible), -1)[:remaining].float()
            y = observe(kwargs, [args.held])[0][:remaining].float()
            targets.append(y.cpu())
            for name, (matrix,offset) in methods.items():
                predictions[name].append((x @ matrix + offset).cpu())
            paths.extend(batch[5][:remaining])
            ids.extend(labels[:remaining])
            cams.extend(cameras[:remaining])
    finally:
        hook.remove()
    assert len(set(paths)) == runner.NQ == len(paths) and not train_keys.intersection(paths)
    # Training labels are re-indexed; checking integer labels across splits would be invalid.
    ids, cams = np.asarray(ids), np.asarray(cams)
    y = torch.cat(targets)
    mean = train_mean.cpu()
    centered = (y - mean).flatten(1)
    floor = centered.square().mean().item()
    rows, arrays = {}, dict(id=ids, camera=cams)
    for name, blocks in predictions.items():
        pred = torch.cat(blocks)
        error = (pred-y).square().mean((1, 2))
        centered_pred = (pred-mean).flatten(1)
        cosine = F.cosine_similarity(centered_pred, centered, dim=1)
        centered_sim = (F.normalize(centered_pred) @ F.normalize(centered).T).numpy()
        local, remote = camera_matched_identity_gap(centered_sim, ids, cams)
        similarity = F.normalize(pred.flatten(1)) @ F.normalize(y.flatten(1)).T
        ap, r1 = ap_and_rank1(similarity.numpy(), ids, cams)
        rows[name] = dict(mse=error.mean().item(), r2=1-error.mean().item()/floor,
                          centered_cosine=cosine.mean().item(), mAP=100*ap.mean(), rank1=100*r1.mean())
        arrays[name+"_ap"], arrays[name+"_mse"] = ap, error.numpy()
        arrays[name+"_same_capture_gap"], arrays[name+"_cross_camera_gap"] = local, remote
        rows[name].update(same_capture_gap=float(np.nanmean(local)), cross_camera_gap=float(np.nanmean(remote)),
                          eligible_cross_camera=int(np.isfinite(remote).sum()))
    np.savez_compressed(args.out / "queries.npz", **arrays)
    ceiling=target_dictionary_ceiling(y-mean,torch.cat(predictions["joint_train_mean_calibrated"])-mean,d[args.held])
    info = dict(seed=args.seed, held=f.core.MODALITIES[args.held], rank=rank, width=width,
                train_observation_rows=count, train_samples=len(train_keys), test_samples=len(ids),
                train_mean_reference_mse=floor, direct_penalty=direct_lam, latent_penalty=latent_lam,
                affine_penalties=affine_lam,validation_train_identities=len(val_ids), source_checkpoint=runner.checkpoint_hash(delta),
                dictionary_ceiling=ceiling,results=rows)
    runner.atomic_json(args.out / "result.json", info)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "readouts", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(1111, 1112, 1113), required=True)
    parser.add_argument("--held", type=int, choices=(0, 1, 2), required=True)
    options = parser.parse_args()
    run(options)
