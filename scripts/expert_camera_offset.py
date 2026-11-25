"""Distill within-identity camera offsets into the existing specific expert bottlenecks."""
from contextlib import ExitStack,contextmanager
import torch
from torch.nn import functional as F


SENSORS = ("rgb", "nir", "tir")


def regions(tokens, mask, shape):
    b = len(tokens)
    feats = tokens.reshape(b, *shape, -1).chunk(2, 1)
    masks = mask.reshape(b, *shape, 1).chunk(2, 1)
    return torch.stack([(x*m).sum((1,2))/m.sum((1,2)).clamp_min(1) for x,m in zip(feats,masks)],1)


def fit_offsets(observed, identities, cameras):
    """Remove identity means before estimating camera effects, retaining only connected contrasts."""
    ids = identities.unique(return_inverse=True)[1]
    n = ids.bincount()[:, None]
    one = F.one_hot(cameras).to(observed)
    x = observed.flatten(1)
    def demean(u):
        return u-u.new_zeros(len(n),u.size(1)).index_add_(0,ids,u)[ids]/n[ids]
    b = demean(one)
    raw = torch.linalg.pinv(b.T@b,hermitian=True)@(b.T@demean(x))
    return (raw-one.mean(0)@raw).reshape(-1,*observed.shape[1:])


def fit_student(design, targets, penalty=.1):
    # Features include the route probability so the deployed offset uses the native gate.
    z = design.flatten(0,1).double()
    y = targets.flatten(0,1).double()
    gram = z.T@z
    reg = (penalty*gram.diag().mean()).clamp_min(1e-12)
    return torch.linalg.solve(gram+reg*torch.eye(len(gram),device=z.device,dtype=z.dtype),z.T@y).float()


def fit_scaled_student(design,targets,penalty=.1):
    """Condition the existing hidden channels, then fold the fit into the same final affine layer."""
    z=design.flatten(0,1).double()
    y=targets.flatten(0,1).double()
    bias=z[:,-1:]
    denom=bias.square().sum().clamp_min(1e-12)
    mean=(z[:,:-1]*bias).sum(0)/denom
    centered=z[:,:-1]-bias*mean
    scale=(centered.square().sum(0)/denom).sqrt().clamp_min(1e-4)
    standardized=centered/scale
    gram=standardized.T@standardized
    eye=torch.eye(len(gram),device=z.device,dtype=z.dtype)
    reg=(penalty*gram.diag().mean()).clamp_min(1e-12)
    w=torch.linalg.solve(gram+reg*eye,standardized.T@y)/scale[:,None]
    intercept=(y*bias).sum(0)/denom-mean@w
    return torch.cat((w,intercept[None])).float()


def fit_context(design,cams):
    """Fit a low-rank correction using the two regions of a single expert's hidden activations."""
    x=design.double().flatten(1)
    mu=x.mean(0)
    z=F.normalize(x-mu)
    zm=z.mean(0)
    z=z-zm
    # The last design channel carries the sample's actual gate and router scale.
    gate=design[:,:,-1].amax(1,keepdim=True).double()
    y=F.one_hot(cams).double()/gate.clamp_min(1e-6)
    ym=y.mean(0)
    gram=z.T@z
    reg=(.1*gram.diag().mean()).clamp_min(1e-12)
    w=torch.linalg.solve(gram+reg*torch.eye(len(gram),device=z.device,dtype=z.dtype),z.T@(y-ym))
    return {k:a.float() for k,a in dict(mu=mu,zm=zm,ym=ym,w=w).items()}


def fit_paired_context(design, raw, ids, cams):
    """Learn specific-expert directions from within-identity changes across cameras."""
    rank=cams.unique().numel()-1
    blocks=[]
    for identity in ids.unique():
        members=ids==identity
        cameras=cams[members].unique()
        if len(cameras)>1:
            blocks.append([members & (cams==c) for c in cameras])
    if len(blocks)<rank:
        raise ValueError("Insufficient cross-camera training identities for estimating residual directions.")
    beta, regressors=[],[]
    for sensor in range(3):
        x=design[:,sensor].flatten(1).double()
        mu=x.mean(0)
        x=F.normalize(x-mu)
        y=F.normalize(raw[:,sensor].double(),dim=-1).flatten(1)
        gate=design[:,sensor,:,-1].double().amax(1)
        z,d=[],[]
        for groups in blocks:
            yy=torch.stack([y[g].mean(0) for g in groups])
            gg=torch.stack([gate[g].mean() for g in groups]).clamp_min(1e-6)
            z.extend(x[g].mean(0) for g in groups)
            d.extend((yy-yy.mean(0))/gg[:,None])
        z,d=torch.stack(z),torch.stack(d)
        zm,dm=z.mean(0),d.mean(0)
        z=z-zm
        gram=z@z.T
        reg=(.1*gram.diag().mean()).clamp_min(1e-12)
        w=z.T@torch.linalg.solve(gram+reg*torch.eye(len(z),device=z.device,dtype=z.dtype),d-dm)
        basis=torch.linalg.svd(z@w,full_matrices=False).Vh[:rank]
        beta.append(basis.reshape(rank,2,-1).float())
        regressors.append({k:t.float() for k,t in dict(mu=mu,zm=zm,ym=dm@basis.T,w=w@basis.T).items()})
    return torch.stack(beta,1),regressors


class SpecificOffsetStudy:
    def __init__(self,system):
        self.system = system
        self.router = system.model.coda_head.property_expert_router
        self.design, self.raw = {}, {}
        self.weights = None
        self.context = None
        self.beta = None
        self.mode = "collect"

    def encode_hidden(self,index,expert,tokens):
        return expert.adapter[:-1](tokens)

    def hook(self,index):
        def act(expert,args,out):
            if self.mode in ("frozen","explicit","all_off"):
                return
            update,gate = out
            mask = self.system.masks[index]
            raw = self.system.specific[index]
            h = self.encode_hidden(index,expert,args[0])
            h = torch.cat((h,torch.ones_like(h[...,:1])),-1)
            design = h * gate.unsqueeze(-1)
            if self.mode == "collect":
                self.raw[index] = regions(raw,mask,self.system.shape)
                self.design[index] = regions(design,mask,self.system.shape)*self.router.residual_scale
                return
            if self.context is None:
                delta = (design@self.weights[index]).masked_fill(~mask[...,None],0.)
            else:
                # Both regions inform the coefficient. The train-estimated camera
                # directions determine which token channels the expert may adjust.
                reg=self.context[index]
                z=regions(design,mask,self.system.shape).flatten(1).float()*self.router.residual_scale
                coeff=(F.normalize(z-reg["mu"])-reg["zm"])@reg["w"]+reg["ym"]
                shift=-(coeff@self.beta[:,index].flatten(1)).reshape(len(z),2,-1)
                shift=shift*regions(raw,mask,self.system.shape).norm(dim=-1,keepdim=True)
                rows,cols=self.system.shape
                sign=torch.arange(rows,device=z.device)>=(rows+1)//2
                delta=shift[:,sign.long().repeat_interleave(cols)]*gate.unsqueeze(-1)
                delta=delta.masked_fill(~mask[...,None],0.).to(update)
            if self.mode in ("region","both"):
                self.system.specific[index] = raw + self.router.residual_scale * delta
            if self.mode in ("native","both"):
                return update+delta,gate
        return act

    def install(self,stack):
        for i,name in enumerate(SENSORS):
            handle=self.router.experts[name+"_specific"].register_forward_hook(self.hook(i))
            stack.callback(handle.remove)

    def fit(self,raw,design,ids,cams):
        # Native pooling normalizes each region before concatenation. Fit in these
        # units so high-energy regions do not implicitly receive greater weight.
        lengths=raw.norm(dim=-1,keepdim=True).clamp_min(1e-8)
        beta=fit_offsets((raw/lengths).double(),ids,cams).float()
        self.weights=[fit_student(design[:,i]/lengths[:,i],-beta[cams,i]) for i in range(3)]
        return beta


@contextmanager
def calibrated_specific_experts(system,artifact,mode="both"):
    """Apply the trained correction inside the three specific experts of a regional RoleSystem."""
    if mode not in ("native","region","both"):
        raise ValueError(mode)
    if artifact["version"]!=1 or tuple(artifact["sensors"])!=SENSORS or tuple(artifact["shape"])!=tuple(system.shape):
        raise ValueError("Expert calibration does not match this model's spatial grid or sensors.")
    study=SpecificOffsetStudy(system)
    device=next(system.parameters()).device
    study.beta=artifact["beta"].to(device=device,dtype=torch.float32)
    study.context=[{k:v.to(device=device,dtype=torch.float32) for k,v in entry.items()} for entry in artifact["context"]]
    if len(study.context)!=3 or study.beta.ndim!=4 or study.beta.shape[1:3]!=(3,2):
        raise ValueError("Expected three sensor calibrations and two regional directions per sensor.")
    study.mode=mode
    with ExitStack() as stack:
        study.install(stack)
        yield study
