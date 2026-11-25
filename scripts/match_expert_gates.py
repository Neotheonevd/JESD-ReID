"""Replay a plain pooled-residual control using the learned experts' actual gates."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from appendix_regional_ablation import score
from expert_camera_offset import fit_paired_context
from validate_expert_identity_contrast import shifts


def design_from_regions(regions,gate,centers,bases):
    output=[]
    for s in range(3):
        x=(regions.select(-3,s)-centers[s])@bases[s]
        site_gate=gate.select(-3,s)
        output.append(torch.cat((x,torch.ones_like(x[...,:1])),dim=-1)*site_gate)
    return torch.stack(output,-3)


def run(folder,metric_path):
    train=torch.load(folder/"train_activations.pt",weights_only=True)
    test=torch.load(folder/"frozen_test_views.pt",weights_only=True)
    gates=torch.load(folder/"expert_test_design.pt",weights_only=True)
    assert test["paths"]==gates["paths"]
    for key in ("id","camera"):
        torch.testing.assert_close(test[key],gates[key])
    raw=F.normalize(train["raw"],dim=-1)
    width=train["design"].size(-1)-1
    centers,bases=[],[]
    for sensor in range(3):
        points=raw[:,sensor].flatten(0,1).double()
        mean=points.mean(0)
        values=points-mean
        centers.append(mean.float())
        bases.append(torch.linalg.eigh(values.T@values).eigenvectors[:,-width:].float())
    centers,bases=torch.stack(centers),torch.stack(bases)
    training=design_from_regions(raw,train["design"][...,-1:],centers,bases)
    assert training.shape==train["design"].shape
    beta,reg=fit_paired_context(training,raw,train["ids"],train["cams"])
    expert=torch.load(folder/"paired_calibration.pt",weights_only=True)
    digest=hashlib.sha256(metric_path.read_bytes()).hexdigest()
    assert digest==expert["readout"]
    artifact=dict(version=1,seed=expert["seed"],code_mode=expert["code_mode"],
                  checkpoint=expert["checkpoint"],readout=digest,centers=centers,bases=bases,
                  beta=beta,context=reg,width=width)
    torch.save(artifact,folder/"matched_gate_readout.pt")
    obs=(test["specific"]*math.sqrt(6)).reshape(len(test["id"]),2,3,2,-1)
    design=design_from_regions(obs,gates["design"][...,-1:],centers,bases)
    change=shifts((beta,reg),design.flatten(0,1)).reshape_as(obs)
    corrected=F.normalize(obs-change,dim=-1)*(obs.norm(dim=-1,keepdim=True)>1e-6)
    metric=torch.load(metric_path,weights_only=True)
    base=test["base"].mean(1)
    base=F.normalize(((base*metric["base_icc"])@metric["rotation"])*metric["base_shrinkage"])
    specific=F.normalize(corrected.flatten(2).mean(1)*metric["specific_icc"])
    vec=torch.cat((base*math.sqrt(8/9),specific/3),1)
    ids,cams=test["id"].numpy(),test["camera"].numpy()
    row,arrays=score(torch.cat((vec,vec)),len(ids),np.tile(ids,2),np.tile(cams,2))
    np.savez_compressed(folder/"matched_gate_readout.npz",**arrays,id=ids,camera=cams,path=test["paths"])
    (folder/"matched_gate_readout.json").write_text(json.dumps(row,indent=2))
    print(folder.name,row["mAP"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("metric",type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    run(args.folder,args.metric)
