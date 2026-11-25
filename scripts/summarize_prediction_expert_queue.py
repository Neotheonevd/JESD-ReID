"""Summarize completed paired cells only. Seeds share test identities."""
import argparse
import json
from pathlib import Path
import numpy as np


def interval(delta, ids):
    group=np.unique(ids)
    weight=np.random.default_rng(20261124).multinomial(len(group),np.ones(len(group))/len(group),5000)
    sums=np.array([delta[ids==i].sum() for i in group])
    sizes=np.array([(ids==i).sum() for i in group])
    return np.quantile((weight@sums)/(weight@sizes),[.025,.975]).tolist()


def paired_gallery_effect(folders, corrected, reference, metric="ap"):
    """Aggregate complete, aligned query lists. Seeds are repeated measurements of the same queries."""
    deltas=[]
    first=None
    for folder in folders:
        left=folder/(corrected+".npz")
        right=folder/(reference+".npz")
        if not left.exists() or not right.exists():
            return None
        with np.load(left) as a,np.load(right) as b:
            if metric not in a or metric not in b:
                return None
            for key in ("id","camera","path"):
                np.testing.assert_array_equal(a[key],b[key])
                if first is not None:
                    np.testing.assert_array_equal(a[key],first[key])
            if first is None:
                first={key:a[key].copy() for key in ("id","camera","path")}
            deltas.append(100*(a[metric].astype(float)-b[metric].astype(float)))
    if not deltas:
        return None
    mean=np.mean(deltas,axis=0)
    return dict(mean=float(mean.mean()),by_seed=[float(v.mean()) for v in deltas],
                identity_interval=interval(mean,first["id"]))


def run(folder):
    seeds=(1111,1112,1113)
    summary={"completed":[],"experts":{},"predictions":{}}
    for sub in sorted(folder.glob("*/result.json")):
        summary["completed"].append(sub.parent.name)
    for variant in ("native","regional","centered","centered_camera","masked"):
        if any(not (folder/f"{s}_{variant}/result.json").exists() for s in seeds):
            continue
        aligned=[]
        for s in seeds:
            path=folder/f"{s}_{variant}"
            result=json.loads((path/"result.json").read_text())
            on=dict(np.load(path/"on.npz"))
            off=dict(np.load(path/"all_corrections_off.npz"))
            for k in ("id","path"):
                np.testing.assert_array_equal(on[k],off[k])
                if aligned:
                    np.testing.assert_array_equal(on[k],aligned[0][0][k])
            aligned.append((on,off,result))
        delta=np.mean([100*(on["ap"]-off["ap"]) for on,off,_ in aligned],axis=0)
        summary["experts"][variant]=dict(on_mAP=np.mean([100*a["ap"].mean() for a,_,_ in aligned]),
            on_minus_all_off=delta.mean(),by_seed=[100*(a["ap"]-b["ap"]).mean() for a,b,_ in aligned],
            identity_interval=interval(delta,aligned[0][0]["id"]))
    if "centered" in summary["experts"] and "regional" in summary["experts"]:
        differences=[]
        for s in seeds:
            records=[json.loads((folder/f"{s}_{v}/result.json").read_text()) for v in ("centered","regional")]
            for key in ("batch_hash","checkpoint","readout","epochs","mix"):
                assert records[0][key]==records[1][key],key
            a,b=[dict(np.load(folder/f"{s}_{v}/on.npz")) for v in ("centered","regional")]
            np.testing.assert_array_equal(a["path"],b["path"])
            differences.append(100*(a["ap"]-b["ap"]))
        effects=np.mean(differences,axis=0)
        summary["experts"]["centered_minus_regional"]=dict(mean=effects.mean(),
            by_seed=[z.mean() for z in differences],identity_interval=interval(effects,a["id"]))
    for i,sensor in enumerate(("rgb","nir","tir")):
        paths=[]
        for s in seeds:
            path=folder/f"{s}_{sensor}"
            if not (path/"result.json").exists():
                path=folder/f"bank_{s}_{i}"
            if (path/"result.json").exists():
                paths.append(path)
        if len(paths)!=3:
            continue
        records=[dict(np.load(p/"queries.npz")) for p in paths]
        ids=records[0]["id"]
        for a in records[1:]:
            np.testing.assert_array_equal(a["id"],ids)
            np.testing.assert_array_equal(a["camera"],records[0]["camera"])
        for comparator in ("direct_rank_matched","refit_target_dictionary","direct_affine","refit_affine"):
            shared="joint_train_mean_calibrated" if comparator.endswith("_affine") else "joint"
            if any(comparator+"_ap" not in a or shared+"_ap" not in a for a in records):
                continue
            delta=np.mean([100*(a[shared+"_ap"]-a[comparator+"_ap"]) for a in records],axis=0)
            err=np.mean([a[shared+"_mse"]-a[comparator+"_mse"] for a in records],axis=0)
            row=dict(shared_variant=shared,joint_minus_comparator_mAP=delta.mean(),
                identity_interval=interval(delta,ids),joint_minus_comparator_mse=float(err.mean()))
            if all(shared+"_cross_camera_gap" in a for a in records):
                gap=np.mean([a[shared+"_cross_camera_gap"]-a[comparator+"_cross_camera_gap"] for a in records],axis=0)
                row["cross_camera_identity_gap_difference"]=float(np.nanmean(gap))
            summary["predictions"][sensor+"_"+comparator]=row
    for task,pairs in {
        "official_test_pilot":[("pretrained","all_off"),("masked","native"),("centered","native"),
                               ("centered_camera","centered"),("pretrained_masked","pretrained")],
        "distilled_camera":[("both","frozen"),("region","frozen"),("native","frozen"),("both","explicit"),
                            ("both","all_off"),("explicit","frozen"),("explicit","explicit_all_off")],
    }.items():
        group=[folder/f"{task}_{s}" for s in seeds]
        if not all((p/"result.json").exists() for p in group):
            continue
        table={}
        for left,right in pairs:
            changes=[]
            keys=None
            for p in group:
                with np.load(p/(left+".npz")) as a,np.load(p/(right+".npz")) as b:
                    for key in ("path","id","camera"):
                        np.testing.assert_array_equal(a[key],b[key])
                    if keys is not None:
                        np.testing.assert_array_equal(a["path"],keys)
                    keys,ids=a["path"],a["id"]
                    changes.append(100*(a["ap"]-b["ap"]))
            average=np.mean(changes,axis=0)
            table[left+"_minus_"+right]=dict(mAP_points=float(average.mean()),by_seed=[float(x.mean()) for x in changes],
                                              identity_interval=interval(average,ids))
        summary[task]=table
    experts=[folder/f"distilled_camera_{s}" for s in seeds]
    for prefix in ("cv_","context_","paired_"):
        if not all((p/(prefix+"retrieval.json")).exists() for p in experts):
            continue
        table={}
        comparisons=[(prefix+k,prefix+"frozen") for k in ("native","region","both")]
        if all((p/"result.json").exists() for p in experts):
            comparisons.extend([(prefix+"both","both"),(prefix+"both","explicit"),(prefix+"both","all_off")])
        for left,right in comparisons:
            changes=[]
            for p in experts:
                with np.load(p/(left+".npz")) as a,np.load(p/(right+".npz")) as b:
                    np.testing.assert_array_equal(a["path"],b["path"])
                    ids=a["id"]
                    changes.append(100*(a["ap"]-b["ap"]))
            delta=np.mean(changes,axis=0)
            table[left+"_minus_"+right]=dict(mean=float(delta.mean()),by_seed=[float(v.mean()) for v in changes],
                                              identity_interval=interval(delta,ids))
        summary[prefix+"experts"]=table
    independent=[folder/f"distilled_camera_independent_{s}" for s in seeds]
    for prefix in ("context_","paired_"):
        if not all((p/(prefix+"retrieval.json")).exists() for p in experts+independent):
            continue
        table={}
        paired_by_mode={}
        for mode in ("frozen","native","region","both"):
            differences=[]
            for a,b in zip(experts,independent):
                with np.load(a/(prefix+mode+".npz")) as sh,np.load(b/(prefix+mode+".npz")) as ind:
                    for key in ("path","id","camera"):
                        np.testing.assert_array_equal(sh[key],ind[key])
                    if differences:
                        np.testing.assert_array_equal(ids,sh["id"])
                        np.testing.assert_array_equal(paths,sh["path"])
                    ids,paths=sh["id"],sh["path"]
                    differences.append(100*(sh["ap"]-ind["ap"]))
            effect=np.mean(differences,axis=0)
            paired_by_mode[mode]=np.stack(differences)
            table[mode]=dict(shared_minus_independent_mAP=float(effect.mean()),
                by_seed=[float(x.mean()) for x in differences],identity_interval=interval(effect,ids))
        interaction=paired_by_mode["both"]-paired_by_mode["frozen"]
        table["change_in_shared_minus_independent"]=dict(
            mean=float(interaction.mean()),by_seed=interaction.mean(1).tolist(),
            identity_interval=interval(interaction.mean(0),ids))
        summary["paired_code_modes_with_"+prefix+"calibration"]=table
    dictionaries=[folder/f"dictionary_full_{s}" for s in seeds]
    if all((p/"result.json").exists() for p in dictionaries):
        table={}
        for baseline in ("frozen","visible_only"):
            metrics={}
            for h,name in enumerate(("RGB","NIR","TIR")):
                changes={"mse":[],"ap":[]}
                for p in dictionaries:
                    with np.load(p/"visible_and_predict.npz") as a,np.load(p/(baseline+".npz")) as b:
                        ids=a["id"]
                        np.testing.assert_array_equal(ids,b["id"])
                        np.testing.assert_array_equal(a["camera"],b["camera"])
                        for metric in changes:
                            key=f"held_{h}_"+metric
                            changes[metric].append((100 if metric=="ap" else 1)*(a[key]-b[key]))
                metrics[name]={}
                for metric,values in changes.items():
                    diffs=np.mean(values,axis=0)
                    metrics[name][metric]=dict(mean=float(diffs.mean()),by_seed=[float(z.mean()) for z in values],
                                               identity_interval=interval(diffs,ids))
            if all((p/"retrieval.json").exists() for p in dictionaries):
                values=[]
                for p in dictionaries:
                    with np.load(p/"retrieval_visible_and_predict.npz") as a,np.load(p/("retrieval_"+baseline+".npz")) as b:
                        np.testing.assert_array_equal(a["path"],b["path"])
                        ids=a["id"]
                        values.append(100*(a["ap"]-b["ap"]))
                diffs=np.mean(values,axis=0)
                metrics["full_retrieval_mAP"]=dict(mean=float(diffs.mean()),by_seed=[float(z.mean()) for z in values],
                                                   identity_interval=interval(diffs,ids))
            table["visible_and_predict_minus_"+baseline]=metrics
        summary["dictionary_refit"]=table
    for label,folders in (("shared",experts),("independent",independent)):
        comparisons={}
        for left,right in (("paired_region","matched_gate_readout"),("paired_region","readout_pca_matched_width"),
                           ("paired_region","readout_raw"),("paired_region","matched_random_region"),
                           ("paired_region","paired_frozen")):
            row=paired_gallery_effect(folders,left,right)
            if row is not None:
                comparisons[left+"_minus_"+right]=row
            if right=="paired_frozen":
                row=paired_gallery_effect(folders,left,right,"cross_camera_only_ap")
                if row is not None:
                    comparisons["other_camera_gallery_"+left+"_minus_"+right]=row
        if comparisons:
            summary["matched_expert_controls_"+label]=comparisons
        allocation={}
        for gallery in ("official","other_camera_gallery"):
            files=[path/("region_attribution_"+gallery+".npz") for path in folders]
            if all(p.exists() for p in files):
                by_sensor={key:[] for key in ("RGB","NIR","TIR","total")}
                first=None
                for path in files:
                    with np.load(path) as data:
                        if first is not None:
                            for key in ("path","id","camera"):
                                np.testing.assert_array_equal(first[key],data[key])
                        first={key:data[key] for key in ("path","id","camera")}
                        for key in by_sensor:
                            by_sensor[key].append(data[key])
                allocation[gallery]={}
                for key,changes in by_sensor.items():
                    delta=np.mean(changes,axis=0)
                    allocation[gallery][key]=dict(mean=float(delta.mean()),by_seed=[float(x.mean()) for x in changes],
                        identity_interval=interval(delta,first["id"]))
        if allocation:
            summary["regional_gain_by_sensor_"+label]=allocation
    for recipe in ("validated","retained"):
        tuning=[folder/f"dictionary_{recipe}_{s}" for s in seeds]
        ordinary=[folder/f"distilled_camera_{s}" for s in seeds]
        changes=[]
        identity=None
        for varied,original in zip(tuning,ordinary):
            if not (varied/"retrieval_visible_and_predict.npz").exists():
                break
            with np.load(varied/"retrieval_visible_and_predict.npz") as a,np.load(original/"context_frozen.npz") as b:
                for key in ("id","camera","path"):
                    np.testing.assert_array_equal(a[key],b[key])
                if identity is not None:
                    np.testing.assert_array_equal(a["id"],identity)
                identity=a["id"]
                changes.append(100*(a["ap"]-b["ap"]))
        if len(changes)==len(seeds):
            mean=np.mean(changes,axis=0)
            summary["dictionary_full_input_"+recipe]=dict(
                mean=float(mean.mean()),by_seed=[float(v.mean()) for v in changes],identity_interval=interval(mean,identity))
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    args=p.parse_args()
    stats=run(args.directory)
    print(json.dumps(stats,indent=2))
