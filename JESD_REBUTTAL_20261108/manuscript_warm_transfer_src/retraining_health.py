"""Record decoder health and actual unscaled training gradients."""
from pathlib import Path
import json
import os
import torch

ROOT = Path(os.environ['JESD_HEALTH_DIR']) if 'JESD_HEALTH_DIR' in os.environ else None


def assert_decoder_health(model):
    if hasattr(model,'module'):model=model.module
    decoder=model.coda_head.common_funnel.decoder_attention
    for name,p in decoder.named_parameters():
        if name.endswith('weight'):
            if not torch.isfinite(p).all() or float(p.detach().abs().max())<1e-8:
                raise RuntimeError('Degenerate decoder parameter: '+name)


def record(model, optimizer, epoch, step):
    if ROOT is None:return
    if step != 1 and step % 48 != 0:return
    assert_decoder_health(model)
    if hasattr(model,'module'):model=model.module
    selected=('common_funnel.decoder_attention','common_funnel.shared_dictionary',
              'deformable_fusion.offset','stage2_modal_interactive','classifier_coda')
    rows={}
    for name,p in model.named_parameters():
        if any(k in name for k in selected) and p.requires_grad:
            rows[name]=dict(parameter_norm=float(p.detach().float().norm()),
                            gradient_norm=None if p.grad is None else float(p.grad.detach().float().norm()))
    payload=dict(epoch=int(epoch),step=int(step),parameters=rows)
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'gradient_health.jsonl').open('a') as stream:
        stream.write(json.dumps(payload)+'\n')
