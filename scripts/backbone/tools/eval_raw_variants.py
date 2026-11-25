"""One extraction pass for four direct-distance variants: pre/post BN x flip.

No feature fusion between variants; each is independently evaluated under the
unchanged official query/gallery protocol. No reranking or gallery adaptation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import types

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def forbidden(*args, **kwargs):
    raise RuntimeError('reranking forbidden')


guard = types.ModuleType('utils.reranking')
guard.re_ranking = forbidden
sys.modules['utils.reranking'] = guard

import torch
from config import cfg
from data import make_dataloader
from modeling import make_model
from engine.processor import _temporary_common_gate_override
from utils.metrics import R1_mAP, R1_mAP_eval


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
    if cfg.DATASETS.NAMES != 'RGBNT201':
        raise ValueError('This experiment is scoped to RGBNT201')
    _, _, loader, nq, nc, cameras, views = make_dataloader(cfg)
    model = make_model(cfg, num_class=nc, camera_num=cameras, view_num=views)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    state = state.get('state_dict', state)
    model.load_state_dict({k.removeprefix('module.'): v for k,v in state.items()}, strict=True)
    _temporary_common_gate_override(cfg, model)
    model.cuda().eval()
    captured = {}

    def capture(module, inputs, result):
        captured['before'] = inputs[0].detach()
        captured['after'] = result.detach()

    hook = model.bottleneck_coda.register_forward_hook(capture)
    evaluators = {(neck, flip): R1_mAP_eval(nq, feat_norm=True, reranking=False)
                  for neck in ('before', 'after') for flip in (False, True)}
    with torch.inference_mode():
        for img, pid, cam, cams, view, paths, text in loader:
            images = {k: v.cuda() for k,v in img.items()}
            kwargs = dict(text={k: v.cuda() for k,v in text.items()},
                          cam_label=cams.cuda(), view_label=view.cuda(), img_path=paths)
            model(image=images, **kwargs)
            original = dict(captured)
            model(image={k: v.flip([3]) for k,v in images.items()}, **kwargs)
            for (neck, flip), evaluator in evaluators.items():
                feature = original[neck]
                if flip:
                    feature = (torch.nn.functional.normalize(feature, dim=1) +
                               torch.nn.functional.normalize(captured[neck], dim=1)) / 2
                evaluator.update(({'CODA': feature.cpu()}, pid, cam, paths))
    hook.remove()
    cases = []
    for (neck, flip), evaluator in evaluators.items():
        cmc, mean_ap, *_ = evaluator.compute(['CODA'], ['CODA'])
        cases.append(dict(neck=neck, flip=flip, reranking=False, mAP=float(mean_ap)*100,
                          ranks={str(k): float(cmc[k-1])*100 for k in (1,5,10)}))
    digest = hashlib.sha256()
    with open(args.checkpoint, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    result = dict(checkpoint=args.checkpoint, checkpoint_sha256=digest.hexdigest(),
                  num_query=nq, config=cfg.dump(), variants=cases)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(cases, indent=2), flush=True)


if __name__ == '__main__':
    main()
