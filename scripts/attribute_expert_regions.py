"""Attribute the verified regional-path gain across the three corrected specific experts."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from appendix_regional_ablation import score
from summarize_prediction_expert_queue import interval


def attribute(folder,metric_path):
    test=torch.load(folder/"frozen_test_views.pt",weights_only=True)
    context=torch.load(folder/"expert_test_design.pt",weights_only=True)
    artifact=torch.load(folder/"paired_fit.pt",weights_only=True)
    metric=torch.load(metric_path,weights_only=True)
    assert test["paths"]==context["paths"] and len(set(test["paths"]))==836
    for key in ("id","camera"):
        torch.testing.assert_close(test[key],context[key])
    ids,cam=test["id"],test["camera"]
    base=test["base"].mean(1)
    base=F.normalize(((base*metric["base_icc"])@metric["rotation"])*metric["base_shrinkage"])
    native=(test["specific"]*math.sqrt(6)).reshape(len(ids),2,3,2,-1)
    corrected=native.clone()
    for sensor,reg in enumerate(artifact["context"]):
        features=context["design"][:,:,sensor]
        z=F.normalize(features.flatten(2)-reg["mu"],dim=-1)
        coeff=(z-reg["zm"])@reg["w"]+reg["ym"]
        shift=(coeff@artifact["beta"][:,sensor].flatten(1)).reshape_as(native[:,:,sensor])
        valid=native[:,:,sensor].norm(dim=-1,keepdim=True)>1e-6
        corrected[:,:,sensor]=F.normalize(native[:,:,sensor]-shift*features[...,-1:],dim=-1)*valid
    effects={}
    rows={}
    other={}
    positive=(ids[:,None]==ids)&(cam[:,None]!=cam)
    assert positive.any(1).all()
    for bits in itertools.product((0,1),repeat=3):
        select=torch.tensor(bits,dtype=torch.bool)[None,None,:,None,None]
        selected=torch.where(select,corrected,native)
        parts=F.normalize(selected.flatten(2).mean(1)*metric["specific_icc"])
        vec=torch.cat((base*math.sqrt(8/9),parts/3),1)
        row,arrays=score(torch.cat((vec,vec)),len(ids),np.tile(ids.numpy(),2),np.tile(cam.numpy(),2))
        key="".join(map(str,bits))
        rows[key]=row
        effects[bits]=arrays["ap"].astype(float)
        order=(vec@vec.T).masked_fill(cam[:,None]==cam,-torch.inf).argsort(1,descending=True)
        pos=positive.gather(1,order)
        other[bits]=((pos*pos.cumsum(1)/torch.arange(1,len(ids)+1)).sum(1)/pos.sum(1)).numpy()
    for bits,source in (((0,0,0),"frozen"),((1,1,1),"region")):
        with np.load(folder/("paired_"+source+".npz")) as literal:
            np.testing.assert_array_equal(test["paths"],literal["path"])
            # Tiny floating point changes can swap ties; check actual query-level replay.
            difference=np.abs(effects[bits]-literal["ap"])
            if difference.mean()>2e-5 or difference.max()>.005:
                raise ValueError(f"Regional reconstruction failed the literal {source} comparison: {difference.max()}")
    def shapley(responses):
        output={}
        for sensor,name in enumerate(("RGB","NIR","TIR")):
            contributions=[]
            for order in itertools.permutations(range(3)):
                prior=order[:order.index(sensor)]
                before=tuple(int(i in prior) for i in range(3))
                after=tuple(int(i in prior or i==sensor) for i in range(3))
                contributions.append(responses[after]-responses[before])
            output[name]=100*np.mean(contributions,axis=0)
        total=100*(responses[(1,1,1)]-responses[(0,0,0)])
        np.testing.assert_allclose(sum(output.values()),total,atol=1e-5)
        output["total"]=total
        return output
    result=dict(interpretation="Shapley allocation of pooled regional changes with native base frozen.",
                scores=rows)
    for label,samples in (("official",effects),("other_camera_gallery",other)):
        attribution=shapley(samples)
        result[label]={key:dict(mean=float(v.mean()),identity_interval=interval(v,ids.numpy()))
                       for key,v in attribution.items()}
        np.savez_compressed(folder/("region_attribution_"+label+".npz"),**attribution,
                            id=ids.numpy(),camera=cam.numpy(),path=test["paths"])
    (folder/"region_attribution.json").write_text(json.dumps(result,indent=2))
    print(folder.name,{k:round(v["mean"],4) for k,v in result["official"].items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("metric",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    attribute(args.folder,args.metric)
