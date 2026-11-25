"""Inspect actual token/observation/decoder scales on a fixed diagnostic subset."""
from pathlib import Path
import json
import os
import torch
from config import cfg
from data import make_dataloader
from modeling import make_model
from engine.processor import _temporary_common_gate_override

torch.set_num_threads(2)
BASE=Path('/root/autodl-tmp/JESD_REBUTTAL_20261108')
mode='independent_same_ridge'
os.environ['JESD_CODE_MODE']=mode
cfg.merge_from_file(str(BASE/'decoder_retraining'/ (mode+'.yml')))
cfg.DATALOADER.NUM_WORKERS=0
cfg.freeze()
_,_,loader,nq,nc,cameras,views=make_dataloader(cfg)
model=make_model(cfg,num_class=nc,camera_num=cameras,view_num=views)
state=torch.load(BASE/'decoder_retraining'/mode/'training/CODA_20.pth',map_location='cpu',weights_only=True)
model.load_state_dict(state,strict=True)
del state
_temporary_common_gate_override(cfg,model)
model.cuda().eval()
rows=[]
def capture(module,args,kwargs,out):
    tokens=[kwargs[n+'_tokens'] for n in module.MODALITIES]
    y=torch.stack([module._modal_candidate(i,tokens[i],kwargs[n+'_text_global']) for i,n in enumerate(module.MODALITIES)],1)
    d=module._dictionaries()
    z=module._solve_independent_codes(y,d)
    slots=torch.einsum('bmkp,mpd->bmkd',z,d)
    rows.append({n:{'input_norm':tokens[i].float().flatten(1).norm(dim=1).tolist(),
                   'text_norm':kwargs[n+'_text_global'].float().norm(dim=1).tolist(),
                   'observation_norm':y[:,i].float().flatten(1).norm(dim=1).tolist(),
                   'explained_slot_norm':slots[:,i].float().flatten(1).norm(dim=1).tolist(),
                   'decoded_norm':out.common_reconstruction[n].float().flatten(1).norm(dim=1).tolist(),
                   'nonzero_fraction':tokens[i].abs().sum(-1).gt(0).float().mean(-1).tolist()}
                 for i,n in enumerate(module.MODALITIES)})
h=model.coda_head.common_funnel.register_forward_hook(capture,with_kwargs=True)
with torch.inference_mode():
    for index,(img,pid,cam,cams,view,paths,text) in enumerate(loader):
        if index==8:break
        model(image={k:v.cuda() for k,v in img.items()},text={k:v.cuda() for k,v in text.items()},cam_label=cams.cuda(),view_label=view.cuda(),img_path=paths)
h.remove()
module=model.coda_head.common_funnel
parameters={k:dict(norm=float(v.float().norm()),max_abs=float(v.abs().max())) for k,v in module.named_parameters()}
summary={}
for n in module.MODALITIES:
    summary[n]={}
    for key in rows[0][n]:
        values=[v for row in rows for v in row[n][key]]
        summary[n][key]=dict(min=min(values),max=max(values),mean=sum(values)/len(values))
result=dict(mode=mode,summary=summary,parameters=parameters,samples=rows)
(BASE/'results/decoder_scale_diagnostic.json').write_text(json.dumps(result,indent=2))
print(json.dumps(summary,indent=2))
