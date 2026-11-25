"""Compare specific corrections using disjoint training identities and training features only."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from expert_camera_offset import fit_paired_context
from expert_identity_contrast import fit_identity_contrast


def shifts(params,features):
    basis,models=params
    corrections=[]
    for s,reg in enumerate(models):
        z=F.normalize(features[:,s].flatten(1)-reg["mu"])
        coeff=(z-reg["zm"])@reg["w"]+reg["ym"]
        shift=(coeff@basis[:,s].flatten(1)).reshape(len(z),2,-1)
        corrections.append(shift*features[:,s,:,-1:])
    return torch.stack(corrections,1)


def validate(features,raw,ids,cams):
    folds=np.array_split(np.random.default_rng(20261125).permutation(ids.unique().cpu().numpy()),3)
    rows={name:[] for name in ("frozen","paired","contrast")}
    for held in folds:
        val=torch.isin(ids,torch.as_tensor(held,device=ids.device))
        fitted=[features[~val],raw[~val],ids[~val],cams[~val]]
        reference=F.normalize(raw[val],dim=-1)
        queries=ids[val]
        cameras=cams[val]
        positive=(queries[:,None]==queries)&(cameras[:,None]!=cameras)
        eligible=positive.any(1)
        corrections=dict(frozen=torch.zeros_like(reference))
        for name,estimator in (("paired",fit_paired_context),("contrast",fit_identity_contrast)):
            corrections[name]=shifts(estimator(*fitted),features[val])
        for name,delta in corrections.items():
            pred=F.normalize(F.normalize(reference-delta,dim=-1).flatten(1))
            similarity=pred@pred.T
            order=similarity.masked_fill(cameras[:,None]==cameras,-torch.inf).argsort(1,descending=True)
            matches=positive.gather(1,order)
            rank=torch.arange(1,len(pred)+1,device=raw.device)
            ap=(matches*matches.cumsum(1)/rank).sum(1)/positive.sum(1).clamp_min(1)
            for identity in queries[eligible].unique():
                i=identity==queries
                groups=[i&(cameras==c) for c in cameras[i].unique()]
                real=torch.stack([reference[g].mean(0) for g in groups])
                truth=real-real.mean(0)
                estimated=torch.stack([delta[g].mean(0) for g in groups])
                error=(estimated-truth).square().mean()
                drift=estimated.mean(0).square().mean()
                rows[name].append([float(error),float(truth.square().mean()),float(drift),
                                   float(ap[i].mean()),int(identity)])
    out={}
    for name,observations in rows.items():
        values=np.array(observations)
        assert len(np.unique(values[:,4]))==len(values)
        out[name]=dict(relative_mse=float(values[:,0].sum()/values[:,1].sum()),
                       center_drift_over_camera_variance=float(values[:,2].sum()/values[:,1].sum()),
                       specific_cross_camera_identity_mAP=float(100*values[:,3].mean()),
                       eligible_ids=len(values))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    for folder in sorted(args.folder.glob("distilled_camera_*")):
        path=folder/"train_activations.pt"
        if not path.exists():
            continue
        data=torch.load(path,weights_only=True)
        result=validate(*(data[k] for k in ("design","raw","ids","cams")))
        output=folder/"within_identity_contrast_validation.json"
        output.write_text(json.dumps(result,indent=2))
        print(folder.name,result,flush=True)
