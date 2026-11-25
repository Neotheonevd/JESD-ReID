"""Fit low-rank specific-expert corrections to within-person camera contrasts."""
import math
import torch
from torch.nn import functional as F


def fit_identity_contrast(design, raw, identities, cameras):
    """Fit the displacement while penalizing motion of each person's camera-averaged center.

    Equal weight per identity and equal weight per camera within an identity.
    The center penalty and contrast fit use the same descriptor units. Test-time
    parameters follow fit_paired_context's schema and need no labels.
    """
    groups=[]
    for identity in identities.unique():
        members=identities==identity
        sites=cameras[members].unique()
        if len(sites)>1:
            groups.append([members & (cameras==site) for site in sites])
    rank=cameras.unique().numel()-1
    if rank<=0 or len(groups)<rank:
        raise ValueError("Insufficient paired training identities for a camera-contrast fit.")
    bases,models=[],[]
    for sensor in range(3):
        observed=design[:,sensor].double().flatten(1)
        mu=observed.mean(0)
        z=F.normalize(observed-mu)
        gate=design[:,sensor,:,-1].double().amax(1,keepdim=True)
        z=gate*torch.cat((z,torch.ones_like(gate)),dim=1)
        y=F.normalize(raw[:,sensor].double(),dim=-1).flatten(1)
        within_x,within_y,centers=[],[],[]
        for views in groups:
            zx=torch.stack([z[group].mean(0) for group in views])
            yy=torch.stack([y[group].mean(0) for group in views])
            centers.append(zx.mean(0))
            within_x.append((zx-zx.mean(0))/math.sqrt(len(views)))
            within_y.append((yy-yy.mean(0))/math.sqrt(len(views)))
        a,b=torch.cat(within_x),torch.cat(within_y)
        centers=torch.stack(centers)
        stacked=torch.cat((a,centers))
        targets=torch.cat((b,b.new_zeros(len(centers),b.size(1))))
        gram=stacked@stacked.T
        ridge=(.1*gram.diag().mean()).clamp_min(1e-12)
        weights=stacked.T@torch.linalg.solve(
            gram+ridge*torch.eye(len(gram),dtype=gram.dtype,device=gram.device),targets)
        basis=torch.linalg.svd(a@weights,full_matrices=False).Vh[:rank]
        low=weights@basis.T
        bases.append(basis.reshape(rank,2,-1).float())
        models.append(dict(mu=mu.float(),zm=torch.zeros_like(mu,dtype=torch.float32),
                           w=low[:-1].float(),ym=low[-1].float()))
    return torch.stack(bases,1),models
