"""Refit the original rank-2 dictionaries with or without held-sensor prediction."""
import torch
from torch.nn import functional as F


def dictionaries(state):
    return F.normalize(state["shared_dictionary"][None]+state["adapter_a"]@state["adapter_b"],dim=-1)


def dictionary_risks(d,moments,ridge=.01):
    """Exact sample-mean visible ridge objective and held-target MSE from paired moments."""
    observed,predicted=[],[]
    for h,(gram,xy,target_energy) in enumerate(moments):
        v=torch.cat([d[i] for i in range(3) if i!=h],dim=1)
        eye=torch.eye(len(v),device=v.device,dtype=v.dtype)
        enc=torch.linalg.solve(v@v.T+ridge*eye,v).T
        # At the minimizing code the penalized residual is ||X||² - <X,ZD>.
        observed.append((gram.trace()-(enc*(gram@v.T)).sum())/v.shape[1])
        gw=enc.T@(gram@enc)
        predicted.append((target_energy+(gw*(d[h]@d[h].T)).sum()-2*((enc.T@xy)*d[h]).sum())/d.shape[-1])
    return torch.stack(observed),torch.stack(predicted)


def reconstruction_drift(d,reference,gram,ridge=.01):
    """Relative change in full-input reconstructed slots, exactly from paired moments."""
    d=torch.cat(list(d),dim=1)
    d0=torch.cat(list(reference),dim=1)
    eye=torch.eye(len(d),dtype=d.dtype,device=d.device)
    e=torch.linalg.solve(d@d.T+ridge*eye,d)
    e0=torch.linalg.solve(d0@d0.T+ridge*eye,d0)
    ge=gram@e.T;ge0=gram@e0.T
    original=((e0@ge0)*(d0@d0.T)).sum()
    new=((e@ge)*(d@d.T)).sum()
    cross=((e@ge0)*(d@d0.T)).sum()
    return (new+original-2*cross)/original.clamp_min(1e-15)


def adjust(initial,moments,mode,prediction_moments=None,steps=24,on_step=None,full_observation_gram=None):
    if mode not in ("visible_only","visible_and_predict"):
        raise ValueError(mode)
    state={k:v.detach().double().clone().requires_grad_(True) for k,v in initial.items()}
    d0=dictionaries(state).detach()
    visible0,held0=dictionary_risks(d0,moments)
    if prediction_moments is not None:
        if mode!="visible_and_predict":
            raise ValueError("A paired prediction target requires a prediction objective.")
        _,held0=dictionary_risks(d0,prediction_moments)
    opt=torch.optim.Adam(state.values(),lr=.001)
    history=[]
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        d=dictionaries(state)
        visible,held=dictionary_risks(d,moments)
        if prediction_moments is not None:
            _,held=dictionary_risks(d,prediction_moments)
        loss=(visible/visible0).mean()+.05*(d-d0).square().sum(-1).mean()
        if mode=="visible_and_predict":
            loss=loss+(held/held0).mean()
        if full_observation_gram is not None:
            loss=loss+reconstruction_drift(d,d0,full_observation_gram)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(state.values(),5.,error_if_nonfinite=True)
        opt.step()
        if on_step is not None:
            with torch.no_grad():
                on_step(step+1,state)
        if step in (0,7,15,23):
            history.append(dict(step_before_update=step,visible=visible.detach().tolist(),held=held.detach().tolist()))
    return {k:v.detach().float() for k,v in state.items()},history
