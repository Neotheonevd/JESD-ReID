"""Numerical and gradient checks for the shared/independent and OT controls."""
from dataclasses import dataclass
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

reference_path = Path(__file__).resolve().parent.parent / "jesd_rewrite_20261116"
if reference_path.is_dir():
    sys.path.insert(0, str(reference_path))

from components import MatchedDecomposition, RoleSystem, cross_modal_identity, ridge_codes
from transport import ResidualTransport, transport_plan


def check_ridge(device):
    y = torch.randn(4, 3, 2, 9, device=device, requires_grad=True)
    d = torch.randn(3, 5, 9, device=device, requires_grad=True)
    valid = torch.tensor([[True, True, True], [False, True, False],
                          [True, True, False], [False, False, False]], device=device)
    penalty = .13
    shared = ridge_codes(y, d, valid, penalty, "shared")
    independent = ridge_codes(y, d, valid, penalty, "independent")
    for i, active in enumerate(valid):
        dd, yy = d.detach().double()[active], y[i].detach().double()[active]
        design = dd.transpose(1, 2).reshape(-1, 5)
        target = yy.transpose(1, 2).reshape(-1, 2)
        expected = torch.linalg.solve(
            design.T @ design + penalty * torch.eye(5, device=device, dtype=design.dtype),
            design.T @ target,
        ).T
        torch.testing.assert_close(shared[i, 0], expected.float(), atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(shared[1, 1], independent[1, 1], atol=2e-6, rtol=2e-6)
    lhs = ((y - torch.einsum("bmkp,mpd->bmkd", shared, d)).square() * valid[..., None, None])
    rhs = ((y - torch.einsum("bmkp,mpd->bmkd", independent, d)).square() * valid[..., None, None])
    full_shared = lhs.sum() + penalty * shared[:, 0].square().sum()
    full_independent = rhs.sum() + penalty * (
        independent.square().sum((1, 2, 3)) / valid.sum(1).clamp_min(1)
    ).sum()
    assert full_independent <= full_shared
    (full_shared + full_independent).backward()
    assert y.grad.isfinite().all() and d.grad.isfinite().all()
    assert y.grad[~valid].count_nonzero() == 0


def check_transport(device):
    left = torch.tensor([[.2, .8, 0.], [0., 0., 0.]], device=device)
    right = torch.tensor([[.4, .6, 0.], [.5, 0., .5]], device=device)
    plan = transport_plan(torch.zeros(2, 3, 3, device=device), left, right, relaxation=1.)
    torch.testing.assert_close(plan.sum(1)[0], right[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(plan.sum(2), left, atol=1e-5, rtol=1e-5)
    t = ResidualTransport(4, 4, topk=8).to(device)
    x = [torch.randn(3, 16, 24, device=device, requires_grad=True) for _ in range(3)]
    masks = [torch.ones(3, 16, dtype=torch.bool, device=device) for _ in range(3)]
    for mask in masks:
        mask[:, 3] = False
        mask[1] = False
    for mode in ("relation", "feature"):
        loss, diagnostics = t(x, x, masks, mode)
        grads = torch.autograd.grad(loss, x)
        assert loss.isfinite() and loss > 0
        torch.testing.assert_close(diagnostics["active_pairs"], loss.new_tensor(2 / 3))
        for g in grads:
            assert g.isfinite().all() and g.abs().sum() > 0
            assert g[:, 3].count_nonzero() == 0 and g[1].count_nonzero() == 0
        hard, details = t(x, x, masks, mode, negatives=(
            torch.tensor([2, 0, 0], device=device), torch.tensor([1, 0, 1], device=device).bool()))
        hard_grad = torch.autograd.grad(hard, x)
        assert all(g.isfinite().all() for g in hard_grad)
        torch.testing.assert_close(details["contrastive_pairs"], hard.new_tensor(2 / 3))
    orthogonal = torch.linalg.qr(torch.randn(24, 24, device=device)).Q
    a, b, c = [p.detach() for p in x]
    original, _ = t([a, b, c], [a, b, c], masks, "relation")
    rotated, _ = t([a @ orthogonal, b, c], [a, b, c], masks, "relation")
    torch.testing.assert_close(original, rotated, atol=2e-6, rtol=2e-6)


@dataclass
class Output:
    common_slots: torch.Tensor
    common_descriptor: torch.Tensor
    modal_common_descriptors: torch.Tensor
    common_reconstruction: dict
    specific_residual: dict
    losses: dict
    statistics: dict


class Fixture(nn.Module):
    MODALITIES = ("rgb", "nir", "tir")
    dim, num_slots, ridge = 12, 4, .1
    volume_eps, volume_weight = 1e-4, .005

    def __init__(self):
        super().__init__()
        self.semantic_queries = nn.Parameter(torch.randn(4, 12))
        self.dictionary = nn.Parameter(torch.randn(3, 6, 12))
        self.modality_position = nn.Parameter(torch.zeros(3, 1, 12))
        self.token_norm = nn.LayerNorm(12)
        self.query_norm = nn.LayerNorm(12)
        self.output_norm = nn.LayerNorm(12)
        self.text_projection = nn.Identity()
        self.modal_cross_attention = nn.MultiheadAttention(12, 3, batch_first=True)
        self.slot_ffn = nn.Linear(12, 12)
        self.decoder_attention = nn.MultiheadAttention(12, 3, batch_first=True)

    def _modal_candidate(self, index, x, text, mask):
        t = x.reshape(len(x), 4, 4, 12)
        return t.mean(2) + text.unsqueeze(1) + self.semantic_queries.unsqueeze(0)

    def _dictionaries(self):
        return F.normalize(self.dictionary, dim=-1)


class FixtureModel(nn.Module):
    def __init__(self, funnel):
        super().__init__()
        self.coda_head = nn.Module()
        self.coda_head.spatial_size = (4, 4)
        self.coda_head.common_funnel = funnel
        self.bottleneck_coda = nn.Identity()

    def forward(self, **kwargs):
        out = self.coda_head.common_funnel(**kwargs)
        self.bottleneck_coda(out.common_descriptor)
        return out


def check_decomposition(device, decoder, *, native=False):
    funnel = MatchedDecomposition(Fixture().to(device), Output, 4, 4, mode="shared",
                                  decoder=decoder, native_projection=native)
    system = RoleSystem(FixtureModel(funnel), common_classes=3).to(device)
    kwargs = {}
    for name in Fixture.MODALITIES:
        x = torch.randn(4, 16, 12, device=device)
        x[:, 0] = 0
        kwargs[name + "_tokens"] = x
        kwargs[name + "_text_global"] = torch.randn(4, 12, device=device)
    funnel.probe = True
    shared, parts = system(**kwargs)
    probe = system.probe_common.detach().clone()
    for name in Fixture.MODALITIES:
        torch.testing.assert_close(shared.common_reconstruction[name] + shared.specific_residual[name],
                                   kwargs[name + "_tokens"], atol=2e-7, rtol=2e-7)
        assert shared.common_reconstruction[name][:, 0].count_nonzero() == 0
    for mode in ("relation", "feature"):
        loss, _ = system.ot(system.specific, system.originals, system.masks, mode)
        grad, dictionary = torch.autograd.grad(loss, (system.specific_adapter[-1].weight,
                                                       funnel.core.dictionary), allow_unused=True,
                                               retain_graph=True)
        assert grad.isfinite().all() and grad.abs().sum() > 0 and dictionary is None
    common_loss = cross_modal_identity(system.common_modal, torch.tensor([1, 1, 2, 2], device=device),
                                       torch.tensor([0, 1, 0, 1], device=device))
    grad = torch.autograd.grad(common_loss, funnel.core.dictionary, retain_graph=True)[0]
    assert grad.isfinite().all() and grad.abs().sum() > 0
    supervised = system.decoded_id_loss(torch.tensor([0, 0, 1, 1], device=device))
    gradient = torch.autograd.grad(supervised, system.decoded_classifier.weight)[0]
    assert gradient.isfinite().all() and gradient.abs().sum() > 0
    funnel.mode = "independent"
    independent, _ = system(**kwargs)
    torch.testing.assert_close(system.probe_common, probe)
    assert not torch.allclose(independent.common_descriptor, shared.common_descriptor)
    observed = torch.randn(4, 3, 4, 12, device=device, requires_grad=True)
    identical = funnel.core.dictionary[:1].expand(3, -1, -1)
    present = torch.ones(4, 3, dtype=torch.bool, device=device)
    independent_loss = funnel.held_out_prediction_loss(observed, identical, present)
    funnel.mode = "shared"
    shared_loss = funnel.held_out_prediction_loss(observed, identical, present)
    torch.testing.assert_close(shared_loss, independent_loss, atol=2e-6, rtol=2e-6)
    assert torch.autograd.grad(shared_loss, observed)[0].isfinite().all()
    funnel.suppress_specific = True
    _, parts = system(**kwargs)
    assert parts["specific"].count_nonzero() == 0


def check_noisy_shared_observations(device):
    d = F.normalize(torch.randn(3, 5, 20, device=device), dim=-1)
    latent = torch.randn(128, 2, 5, device=device)
    ideal = torch.einsum("bkp,mpd->bmkd", latent, d)
    noisy = ideal + .75 * torch.randn_like(ideal)
    valid = torch.ones(128, 3, dtype=torch.bool, device=device)
    shared = ridge_codes(noisy, d, valid, .03, "shared")
    individual = ridge_codes(noisy, d, valid, .03, "independent")
    true_codes = latent[:, None]
    assert (shared - true_codes).square().mean() < (individual - true_codes).square().mean()


if __name__ == "__main__":
    torch.manual_seed(83)
    torch.set_num_threads(2)
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        check_ridge(device)
        check_transport(device)
        for decoder in ("mha", "cosine", "regional"):
            check_decomposition(device, decoder)
        check_decomposition(device, "regional", native=True)
        check_noisy_shared_observations(device)
        print(f"{device}: ridge, masked plan, single-source isolation, and gradient routing pass")

