"""Matched shared/independent fits and an explicit, separately trained residual pathway."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from decomposition import SpatialSlotDecomposition
from transport import ResidualTransport


def ridge_codes(observations, dictionaries, available, ridge, mode):
    """Return one code per modality. Shared duplicates a single jointly fitted code."""
    if mode not in ("shared", "independent"):
        raise ValueError(mode)
    with torch.autocast(device_type=observations.device.type, enabled=False):
        y, d = observations.float(), dictionaries.float()
        rhs = torch.einsum("bmkd,mpd->bmpk", y, d) * available[:, :, None, None]
        gram = d @ d.transpose(-1, -2)
        eye = torch.eye(d.shape[1], device=d.device, dtype=d.dtype)
        if mode == "shared":
            system = torch.einsum("bm,mpq->bpq", available.to(d.dtype), gram) + ridge * eye
            solved = torch.cholesky_solve(rhs.sum(1), torch.linalg.cholesky_ex(system)[0])
            return solved.transpose(-1, -2)[:, None].expand(-1, d.shape[0], -1, -1)
        # If the independent solutions are constrained to be equal, their
        # combined objective is exactly the shared one, even with missing views.
        per_modality = ridge / available.sum(1).clamp_min(1)
        system = gram[None] + per_modality[:, None, None, None] * eye
        return torch.cholesky_solve(rhs, torch.linalg.cholesky_ex(system)[0]).transpose(-1, -2)


class MatchedDecomposition(SpatialSlotDecomposition):
    def __init__(self, core, result_type, rows, cols, *, mode, decoder, predict_weight=0.):
        super().__init__(core, result_type, rows, cols, regional=decoder == "regional")
        self.mode = mode
        self.decoder = decoder
        self.predict_weight = predict_weight
        self.probe = False

    def _decode(self, query, slots):
        if self.decoder == "mha":
            output, _ = self.core.decoder_attention(query, slots, slots, need_weights=False)
            return output
        return self.decode(query, slots)[0]

    def held_out_prediction_loss(self, observations, dictionaries, available):
        modalities = dictionaries.shape[0]
        all_roles = torch.arange(modalities, device=dictionaries.device)
        usable = available.sum(-1) >= 3
        source_mask = available[:, None, :] & (all_roles[:, None] != all_roles[None, :])
        source_observations = observations[:, None].expand(-1, modalities, -1, -1, -1)
        source_codes = ridge_codes(source_observations.flatten(0, 1), dictionaries,
                                   source_mask.flatten(0, 1), self.core.ridge, self.mode)
        source_codes = source_codes.unflatten(0, (-1, modalities))
        predicted_code = (source_codes * source_mask[..., None, None]).sum(2)
        predicted_code = predicted_code / source_mask.sum(-1).clamp_min(1)[..., None, None]
        predicted = torch.einsum("bmkp,mpd->bmkd", predicted_code, dictionaries.float())
        # A prediction target has no gradient through the held-out observation.
        target = observations.detach().float()
        error = (predicted - target).square().mean((2, 3))
        return (error * usable[:, None]).sum() / (usable.sum().clamp_min(1) * modalities)

    def forward(self, **kwargs):
        core = self.core
        names = core.MODALITIES
        tokens = [kwargs[f"{name}_tokens"] for name in names]
        masks = [t.ne(0).any(-1) for t in tokens]
        observations = torch.stack([self.observe(t, mask, kwargs[f"{name}_text_global"], i)
                                    for i, (name, t, mask) in enumerate(zip(names, tokens, masks))], 1)
        available = torch.stack([mask.any(-1) for mask in masks], 1)
        dictionaries = core._dictionaries()
        codes = ridge_codes(observations, dictionaries, available, core.ridge, self.mode)
        slots = torch.einsum("bmkp,mpd->bmkd", codes.to(dictionaries.dtype), dictionaries)
        if not self.initialized:
            if not torch.is_grad_enabled():
                raise RuntimeError("Initialize the position queries on the training split or load a delta.")
            self.initialize_positions(tokens, masks)
        if any(x.shape[1] != self.position.shape[0] for x in tokens):
            raise ValueError(f"Expected token grid {self.shape}.")
        query = self.position.unsqueeze(0).expand(tokens[0].shape[0], -1, -1)
        common = {n: self._decode(query, slots[:, i]).masked_fill(~masks[i].unsqueeze(-1), 0.)
                  for i, n in enumerate(names)}
        residual = {n: t - common[n] for n, t in zip(names, tokens)}
        self.single_source_common = None
        if self.probe:
            # Each role receives only its own Y and D. A shared or independent
            # model with the same parameters produces the same one-source fit.
            gram = dictionaries.float() @ dictionaries.float().transpose(-1, -2)
            eye = torch.eye(dictionaries.shape[1], device=query.device, dtype=gram.dtype)
            rhs = torch.einsum("bmkd,mpd->bmpk", observations.float(), dictionaries.float())
            local = torch.cholesky_solve(rhs, torch.linalg.cholesky_ex(gram + core.ridge * eye)[0])
            local = local.transpose(-1, -2).to(dictionaries.dtype)
            local_slots = torch.einsum("bmkp,mpd->bmkd", local, dictionaries)
            self.single_source_common = {
                n: self._decode(query, local_slots[:, i]).masked_fill(~masks[i].unsqueeze(-1), 0.)
                for i, n in enumerate(names)
            }
        modal = core.output_norm(slots.mean(2))
        descriptor = core.output_norm(modal.mean(1))
        unit = F.normalize(modal.float(), dim=-1)
        gram = unit @ unit.transpose(1, 2)
        eye = torch.eye(len(names), device=query.device, dtype=gram.dtype)
        volume = (gram + core.volume_eps * eye).det().clamp_min(core.volume_eps ** 3).sqrt().mean()
        errors = (observations - slots).float().square().mean(dim=(2, 3))
        fit = (errors * available).sum() / available.sum().clamp_min(1)
        losses = {"common_volume": core.volume_weight * volume, "observation_fit": .025 * fit}
        if self.predict_weight and torch.is_grad_enabled():
            losses["cross_source_prediction"] = self.predict_weight * self.held_out_prediction_loss(
                observations, dictionaries, available
            )
        return self.result_type(
            common_slots=slots.flatten(1, 2), common_descriptor=descriptor,
            modal_common_descriptors=modal, common_reconstruction=common,
            specific_residual=residual,
            losses=losses,
            statistics={"jesd/reconstruction_raw": fit.detach(), "volume_raw": volume.detach()},
        )


def pool(tokens, mask):
    masked_mean = (tokens.float() * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
    return F.normalize(masked_mean, dim=-1, eps=1e-6)


class RoleSystem(nn.Module):
    def __init__(self, model, *, separate_gradients=True, adapter_scale=.25, common_classes=0):
        super().__init__()
        self.model = model
        head = model.coda_head
        self.shape = head.spatial_size
        self.separate_gradients = separate_gradients
        self.adapter_scale = adapter_scale
        dim = head.common_funnel.core.dim
        self.specific_adapter = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64),
                                              nn.GELU(), nn.Linear(64, dim, bias=False))
        nn.init.zeros_(self.specific_adapter[-1].weight)
        self.decoded_classifier = nn.Linear(dim, common_classes, bias=False) if common_classes else None
        self.ot = ResidualTransport(*self.shape)
        self.neck_hook = model.bottleneck_coda.register_forward_hook(self.capture_neck)
        self.role_hook = head.common_funnel.register_forward_hook(self.capture_roles, with_kwargs=True)

    def capture_neck(self, _, args, output):
        self.base = torch.cat([F.normalize(x.float(), dim=-1) for x in (args[0], output)], dim=-1)

    def capture_roles(self, funnel, _, kwargs, output):
        names = funnel.core.MODALITIES
        self.originals = [kwargs[f"{n}_tokens"] for n in names]
        self.masks = [x.ne(0).any(-1) for x in self.originals]
        self.raw_residual = [output.specific_residual[n] for n in names]
        self.common_modal = torch.stack([pool(output.common_reconstruction[n], m)
                                         for n, m in zip(names, self.masks)], 1)
        self.specific = []
        for residual, mask in zip(self.raw_residual, self.masks):
            if self.separate_gradients:
                residual = residual.detach()
            # Scale learned updates in the units of the residual token, keeping
            # the initialization exactly equal to the raw residual.
            scale = residual.detach().float().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            update = self.specific_adapter(residual) * scale * self.adapter_scale
            self.specific.append((residual + update).masked_fill(~mask[..., None], 0.))
        self.probe_common = None
        if funnel.single_source_common is not None:
            self.probe_common = torch.stack([pool(funnel.single_source_common[n], m)
                                             for n, m in zip(names, self.masks)], 1)

    def forward(self, **kwargs):
        output = self.model(**kwargs)
        rows, cols = self.shape
        residual = []
        for feature, mask in zip(self.specific, self.masks):
            patches = feature.reshape(len(mask), rows, cols, -1).chunk(2, dim=1)
            regions = mask.reshape(len(mask), rows, cols).chunk(2, dim=1)
            residual.extend(pool(p.flatten(1, 2), m.flatten(1, 2)) for p, m in zip(patches, regions))
        return output, {"base": F.normalize(self.base, dim=-1),
                        "common": F.normalize(self.common_modal.flatten(1), dim=-1, eps=1e-6),
                        "specific": torch.cat(residual, dim=1) / math.sqrt(len(residual))}

    def decoded_id_loss(self, labels):
        common = self.common_modal.flatten(0, 1)
        weight = F.normalize(self.decoded_classifier.weight, dim=-1)
        logits = 16. * (common @ weight.T)
        ids = labels.repeat_interleave(self.common_modal.shape[1])
        valid = common.detach().ne(0).any(-1)
        loss = F.cross_entropy(logits, ids, label_smoothing=.1, reduction="none")
        return (loss * valid).sum() / valid.sum().clamp_min(1)


WEIGHTS = {"base": .8, "common": .1, "specific": .1}


def embedding(features, roles):
    total = sum(WEIGHTS[role] for role in roles)
    return torch.cat([math.sqrt(WEIGHTS[k] / total) * F.normalize(features[k], dim=-1, eps=1e-6)
                      for k in roles], dim=-1)


def cross_modal_identity(common, labels, cameras):
    batch, n_modal, dim = common.shape
    vector = common.reshape(batch * n_modal, dim)
    distance = torch.cdist(vector.float(), vector.float())
    same = labels.repeat_interleave(n_modal)
    same = same[:, None] == same[None, :]
    camera = cameras.repeat_interleave(n_modal)
    different_camera = camera[:, None] != camera[None, :]
    modality = torch.arange(n_modal, device=labels.device).repeat(batch)
    different_modal = modality[:, None] != modality[None, :]
    present = vector.detach().ne(0).any(-1)
    available = present[:, None] & present[None, :]
    positives = same & different_modal & different_camera & available
    negatives = ~same & different_modal & available
    active = positives.any(1) & negatives.any(1)
    positive = distance.masked_fill(~positives, -torch.inf).max(1).values
    negative = distance.masked_fill(~negatives, torch.inf).min(1).values
    gap = (positive - negative + .3).masked_fill(~active, 0)
    return (.1 * F.softplus(gap / .1) * active).sum() / active.sum().clamp_min(1)

