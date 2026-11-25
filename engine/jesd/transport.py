"""Confidence-weighted transport for modality-specific patch tokens."""
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F


def transport_plan(cost, left_mass, right_mass, epsilon=.12, relaxation=.8, steps=24):
    # Using finite floor values keeps all-padding rows finite. Their support is
    # explicitly cleared after the solve and caller excludes empty samples.
    cost = cost.detach().float()
    log_left = left_mass.float().clamp_min(1e-20).log()
    log_right = right_mass.float().clamp_min(1e-20).log()
    kernel = -cost / epsilon
    u, v = torch.zeros_like(log_left), torch.zeros_like(log_right)
    for _ in range(steps):
        u = relaxation * (log_left - torch.logsumexp(kernel + v[:, None, :], dim=-1))
        v = relaxation * (log_right - torch.logsumexp(kernel + u[:, :, None], dim=-2))
    available = (left_mass > 0)[:, :, None] & (right_mass > 0)[:, None, :]
    return (kernel + u[:, :, None] + v[:, None, :]).exp().masked_fill(~available, 0.)


class ResidualTransport(nn.Module):
    """Match reliable locations while retaining modality-specific values."""

    def __init__(self, rows, cols, topk=24, neighbors=8):
        super().__init__()
        coordinates = torch.stack(torch.meshgrid(torch.linspace(0, 1, rows),
                                                  torch.linspace(0, 1, cols),
                                                  indexing="ij"), dim=-1).reshape(-1, 2)
        self.register_buffer("coordinates", coordinates, persistent=False)
        self.register_buffer("spatial_distance", torch.cdist(coordinates, coordinates),
                             persistent=False)
        self.topk = min(topk, len(coordinates))
        self.neighbors = min(neighbors, len(coordinates) - 1)

    def summarize(self, patches, original, valid, relation):
        # Confidence is computed from frozen observations. The optimizer cannot
        # reduce transport loss merely by reducing a difficult token's weight.
        original = original.detach().float()
        norm = original.norm(dim=-1)
        scale = (norm * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
        confidence = (norm / scale.clamp_min(1e-6)).clamp(.25, 2.)
        indices = confidence.masked_fill(~valid, -1.).topk(self.topk, dim=1).indices
        mass = confidence.gather(1, indices) * valid.gather(1, indices)
        mass = mass / mass.sum(dim=1, keepdim=True).clamp_min(1e-6)
        vectors = F.normalize(patches.float(), dim=-1, eps=1e-5)
        selected = vectors.gather(1, indices.unsqueeze(-1).expand(-1, -1, vectors.shape[-1]))
        if relation:
            # A token's profile compares it to neighboring valid patches in its
            # own modality. Only these relationships are matched across sensors.
            spatial = self.spatial_distance[indices]
            distinct = spatial.ne(0) & valid[:, None, :]
            neighbor = spatial.masked_fill(~distinct, torch.inf).topk(
                self.neighbors, largest=False, dim=-1
            ).indices
            keep = distinct.gather(-1, neighbor)
            batch = torch.arange(len(patches), device=patches.device)[:, None, None]
            nearby = vectors[batch, neighbor]
            local_distance = ((1 - (nearby * selected.unsqueeze(-2)).sum(-1)) * .5).clamp(0., 1.)
            # Pack valid neighbors toward the front before sorting and let
            # invalid entries remain identifiable when comparing profiles.
            selected = local_distance.masked_fill(~keep, 2.).sort(dim=-1).values
        return selected, self.coordinates[indices], mass

    def pair_cost(self, first, second, mode):
        a, xy_a, mass_a = first
        b, xy_b, mass_b = second
        if mode == "feature":
            cost = ((1. - a @ b.transpose(-1, -2)) * .5).clamp(0., 1.)
            support = torch.ones_like(cost, dtype=torch.bool)
        else:
            left, right = a[:, :, None, :], b[:, None, :, :]
            both = (left <= 1.) & (right <= 1.)
            support = both.sum(-1) >= min(3, self.neighbors)
            cost = ((left - right).abs() * both).sum(-1) / both.sum(-1).clamp_min(1)
        geometry = torch.cdist(xy_a, xy_b) / 2 ** .5
        feasible = support & (mass_a[:, :, None] > 0) & (mass_b[:, None, :] > 0)
        plan_cost = (cost + .3 * geometry).masked_fill(~feasible, 20.)
        plan = transport_plan(plan_cost, mass_a, mass_b).masked_fill(~feasible, 0.)
        mass = plan.sum((1, 2))
        active = mass > 1e-8
        return (plan * cost).sum((1, 2)) / mass.clamp_min(1e-8), active, mass

    def forward(self, residual, originals, masks, mode, *, negatives=None):
        if mode not in ("feature", "relation"):
            raise ValueError(f"Unexpected transport mode {mode}")
        summaries = [self.summarize(r, x, m, mode == "relation")
                     for r, x, m in zip(residual, originals, masks, strict=True)]
        terms, valid_pairs, mass_totals, gaps, gap_masks = [], [], [], [], []
        for a, b in combinations(summaries, 2):
            positive, active, mass = self.pair_cost(a, b, mode)
            objective = positive
            if negatives is not None:
                indices, eligible = negatives
                negative, negative_active, _ = self.pair_cost(a, tuple(t[indices] for t in b), mode)
                active_comparison = active & negative_active & eligible
                gap = negative - positive
                margin = .03 * F.softplus((.03 - gap) / .03)
                objective = torch.where(active_comparison, .25 * positive + .75 * margin, positive)
                gaps.append(gap.detach())
                gap_masks.append(active_comparison)
            terms.append(objective)
            valid_pairs.append(active)
            mass_totals.append(mass.detach())
        active = torch.cat(valid_pairs)
        loss = (torch.cat(terms) * active).sum() / active.sum().clamp_min(1)
        diagnostics = {"active_pairs": active.float().mean(), "transport_mass":
                       torch.cat(mass_totals).sum() / active.sum().clamp_min(1)}
        if gaps:
            paired = torch.cat(gap_masks)
            diagnostics["contrastive_pairs"] = paired.float().mean()
            diagnostics["negative_minus_positive_cost"] = (
                (torch.cat(gaps) * paired).sum() / paired.sum().clamp_min(1))
        return loss, diagnostics

