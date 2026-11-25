"""Relational OT over valid selected tokens, with vectorized masked marginals."""
import torch
import torch.nn.functional as F


def _pack(features, cap):
    valid = features.abs().sum(-1).ne(0)
    count = valid.sum(-1)
    # The profiler traces fixed image shapes; use scalar extents rather than
    # CPU shape tensors as CUDA clamp bounds during that trace.
    batch, total, dim = map(int, features.shape)
    take = min(total, cap if cap is not None else total)
    order = (torch.arange(total, device=features.device)[None] + (~valid).long()*total).argsort(-1)
    j = torch.arange(take, device=features.device)[None].expand(batch, -1)
    ranks = torch.where(count[:, None] >= take,
        (j * (count[:, None]-1).clamp_min(0) / max(take-1, 1)).round().long(), j)
    indices = order.gather(1, ranks.clamp_max(total-1))
    keep = j < count[:, None]
    packed = features.gather(1, indices[..., None].expand(-1, -1, dim))
    return packed.masked_fill(~keep[..., None], 0), keep


def masked_pair_ot(module, a, b):
    # FP32 cdist/logsumexp are required even when the outer forward uses AMP.
    with torch.autocast(device_type=a.device.type, enabled=False):
        a, va = _pack(a.float(), module.max_tokens)
        b, vb = _pack(b.float(), module.max_tokens)
        if module.normalize_features:
            a = F.normalize(a, dim=-1, eps=module.eps)
            b = F.normalize(b, dim=-1, eps=module.eps)
        count_a, count_b = va.sum(-1), vb.sum(-1)
        usable = (count_a >= 2) & (count_b >= 2)
        k = min(module.geometry_neighbors, max(int(a.shape[1])-1, 1), max(int(b.shape[1])-1, 1))
        per_sample_k = torch.minimum(count_a-1, count_b-1).clamp(0, k)

        def descriptors(x, valid):
            distance = torch.cdist(x, x)
            eye = torch.eye(x.shape[1], device=x.device, dtype=torch.bool)[None]
            distance = distance.masked_fill(~valid[:, None, :] | eye, float('inf'))
            values = distance.sort(-1).values[..., :k]
            keep = torch.arange(k, device=x.device)[None, None, :] < per_sample_k[:, None, None]
            values = torch.where(keep & valid[..., None], values, 0.)
            scale = (values.sum(-1, keepdim=True)/per_sample_k.clamp_min(1)[:, None, None]).clamp_min(module.eps)
            return values/scale

        da, db = descriptors(a, va), descriptors(b, vb)
        cost = torch.cdist(da, db).square()
        va = va & usable[:, None]
        vb = vb & usable[:, None]
        pair_valid = va[..., None] & vb[:, None, :]
        # Finite sentinels avoid undefined -inf-(-inf) and NaN gradients on
        # empty rows; exp(-10000) is zero in FP32.
        kernel = (-cost/module.sinkhorn_epsilon).masked_fill(~pair_valid, -10000.)
        loga = (-count_a.clamp_min(1).float().log())[:, None].expand_as(va).masked_fill(~va, -10000.)
        logb = (-count_b.clamp_min(1).float().log())[:, None].expand_as(vb).masked_fill(~vb, -10000.)
        u, v = torch.zeros_like(loga), torch.zeros_like(logb)
        for _ in range(module.sinkhorn_iterations):
            u = loga-torch.logsumexp(kernel+v[:, None, :], dim=2)
            v = logb-torch.logsumexp(kernel+u[..., None], dim=1)
        plan = (kernel+u[..., None]+v[:, None, :]).exp().masked_fill(~pair_valid, 0.)
        plan = plan/plan.sum((1, 2), keepdim=True).clamp_min(module.eps)
        loss_plan = plan.detach() if module.detach_transport else plan
        loss = (loss_plan*cost).sum((1, 2)).sum()/usable.sum().clamp_min(1)
        # Fill padded cost cells with each sample's valid mean solely so the
        # existing cost.mean diagnostic remains a mean over real comparisons.
        mean = (cost*pair_valid).sum((1, 2), keepdim=True)/pair_valid.sum((1, 2), keepdim=True).clamp_min(1)
        diagnostic_cost = torch.where(pair_valid, cost, mean)
        return loss, plan, diagnostic_cost
