"""Single-model global/refined complementarity audit, direct distances only.

Equal-weight concatenation is a changed retrieval descriptor (3072D), not a
training improvement. Global-only is a diagnostic, not a JESD replacement result.
"""
import argparse
import hashlib
import json
from pathlib import Path
import math
import eval_raw_variants as base

torch = base.torch
cfg = base.cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('opts', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    cfg.merge_from_file(args.config)
    cfg.merge_from_list(args.opts[1:] if args.opts[:1] == ['--'] else args.opts)
    cfg.TEST.RE_RANKING = 'no'
    cfg.TEST.NECK_FEAT = 'before'
    cfg.TEST.WEIGHT = args.checkpoint
    cfg.freeze()
    _,_,loader,nq,nc,cameras,views = base.make_dataloader(cfg)
    model = base.make_model(cfg,num_class=nc,camera_num=cameras,view_num=views)
    state = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    state = state.get('state_dict',state)
    model.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()},strict=True)
    base._temporary_common_gate_override(cfg,model)
    model.cuda().eval()
    from utils.solver_diagnostics import SolverDiagnostics
    diagnostic=SolverDiagnostics(model.coda_head.common_funnel,limit=128)
    captured = {}

    def global_hook(module, args, kwargs):
        captured['global'] = torch.cat([kwargs[k] for k in ('rgb_global','nir_global','tir_global')],dim=-1).detach()

    def bn_hook(module, inputs, result):
        captured['before'] = inputs[0].detach()
        captured['after'] = result.detach()

    hooks = [model.coda_head.register_forward_pre_hook(global_hook,with_kwargs=True),
             model.bottleneck_coda.register_forward_hook(bn_hook)]
    recipes = ('before','after','global','concat_before','concat_after',
               'concat_before_after','concat_all')
    evaluator_cls = base.R1_mAP if cfg.DATASETS.NAMES == 'MSVR310' else base.R1_mAP_eval
    evaluators = {(name,flip):evaluator_cls(nq,feat_norm=True,reranking=False)
                  for name in recipes for flip in (False,True)}
    with torch.inference_mode():
        for img,pid,cam,cams,view,paths,text in loader:
            images = {k:v.cuda() for k,v in img.items()}
            kwargs = dict(text={k:v.cuda() for k,v in text.items()},
                          cam_label=cams.cuda(),view_label=view.cuda(),img_path=paths)
            variants = []
            for flip in (False,True):
                model(image={k:(v.flip([3]) if flip else v) for k,v in images.items()},**kwargs)
                feature = {k:torch.nn.functional.normalize(v,dim=1) for k,v in captured.items()}
                for neck in ('before','after'):
                    feature['concat_'+neck] = torch.cat((feature[neck],feature['global']),dim=1)/math.sqrt(2)
                feature['concat_before_after'] = torch.cat((feature['before'],feature['after']),dim=1)/math.sqrt(2)
                feature['concat_all'] = torch.cat((feature['before'],feature['after'],feature['global']),dim=1)/math.sqrt(3)
                variants.append(feature)
            for (name,flip),evaluator in evaluators.items():
                feature = (variants[0][name]+variants[1][name])/2 if flip else variants[0][name]
                item = ({'CODA':feature.cpu()},pid,cam)
                evaluator.update((*item,view,paths) if cfg.DATASETS.NAMES == 'MSVR310' else (*item,paths))
    for hook in hooks:
        hook.remove()
    diagnostic.close()
    output.with_suffix('.diagnostics.json').write_text(json.dumps(diagnostic.result(),indent=2))
    cases = []
    for (name,flip),evaluator in evaluators.items():
        cmc,mean_ap,*_ = evaluator.compute(['CODA'],['CODA'])
        cases.append(dict(recipe=name,flip=flip,reranking=False,mAP=float(mean_ap)*100,
                          feature_dim=(4608 if name == 'concat_all' else
                                       3072 if name.startswith('concat') else 1536),
                          ranks={str(k):float(cmc[k-1])*100 for k in (1,5,10)}))
    digest = hashlib.sha256()
    with open(args.checkpoint,'rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            digest.update(chunk)
    output.write_text(json.dumps(dict(checkpoint=args.checkpoint,checkpoint_sha256=digest.hexdigest(),
                                     num_query=nq,config=cfg.dump(),variants=cases),indent=2))
    print(json.dumps(cases,indent=2),flush=True)


if __name__ == '__main__':
    main()
