"""Joint ridge decomposition with a decoder that cannot query the target tokens."""
import torch
from torch import nn
from torch.nn import functional as F


def joint_ridge(observations, dictionaries, available, ridge):
    """Fit one code per slot from the available modalities of each sample."""
    with torch.autocast(device_type=observations.device.type, enabled=False):
        y, d = observations.float(), dictionaries.float()
        mask = available.to(y.dtype)
        gram = d @ d.transpose(-1, -2)
        rhs = torch.einsum("bmkd,mpd,bm->bpk", y, d, mask)
        eye = torch.eye(d.shape[1], dtype=d.dtype, device=d.device)
        system = torch.einsum("bm,mpq->bpq", mask, gram) + ridge * eye
        chol, _ = torch.linalg.cholesky_ex(system)
        return torch.cholesky_solve(rhs, chol).transpose(1, 2)


class SharedSpatialDecomposition(nn.Module):
    """Reuse the warm-start observer/dictionaries and replace the decomposition forward."""

    def __init__(self, core, result_type, rows, cols):
        super().__init__()
        self.core = core
        self.result_type = result_type
        self.shape = (rows, cols)
        self.position = nn.Parameter(core.semantic_queries.new_zeros(rows * cols, core.dim))
        self.initialized = False

    @torch.no_grad()
    def initialize_positions(self, token_maps, masks):
        # The first training batch supplies a dataset-level starting point only.
        # The trainable query is shared by every modality and sample thereafter.
        features = torch.stack([self.core.token_norm(x) for x in token_maps], dim=0)
        visible = torch.stack(masks, dim=0).unsqueeze(-1)
        pooled = (features * visible).sum(dim=(0, 1)) / visible.sum(dim=(0, 1)).clamp_min(1)
        self.position.copy_(pooled)
        self.initialized = True

    def observe(self, tokens, mask, text, index):
        return self.core._modal_candidate(index, tokens, text, mask)

    def decode(self, query, slots):
        reconstructed, _ = self.core.decoder_attention(
            query, slots, slots, need_weights=False
        )
        return reconstructed, None

    def forward(self, **kwargs):
        core = self.core
        tokens = [kwargs[f"{name}_tokens"] for name in core.MODALITIES]
        masks = [x.ne(0).any(-1) for x in tokens]
        observations = torch.stack([
            self.observe(x, mask, kwargs[f"{name}_text_global"], i)
            for i, (name, x, mask) in enumerate(zip(core.MODALITIES, tokens, masks))
        ], dim=1)
        dictionaries = core._dictionaries()
        present = torch.stack([mask.any(-1) for mask in masks], dim=1)
        code = joint_ridge(observations, dictionaries, present, core.ridge)
        slots = torch.einsum("bkp,mpd->bmkd", code.to(dictionaries.dtype), dictionaries)
        if not self.initialized:
            if not self.position.requires_grad or not torch.is_grad_enabled():
                raise RuntimeError("The spatial query must be initialized with a training batch or loaded.")
            self.initialize_positions(tokens, masks)
        if any(x.shape[1] != self.position.shape[0] for x in tokens):
            raise ValueError(f"Expected token grid {self.shape}.")
        query = self.position.unsqueeze(0).expand(tokens[0].shape[0], -1, -1)
        common, residual = {}, {}
        for i, name in enumerate(core.MODALITIES):
            reconstruction, _ = self.decode(query, slots[:, i])
            common[name] = reconstruction.masked_fill(~masks[i].unsqueeze(-1), 0.)
            residual[name] = tokens[i] - common[name]

        modal = core.output_norm(slots.mean(dim=2))
        descriptor = core.output_norm(modal.mean(dim=1))
        compact = (modal - modal.mean(dim=1, keepdim=True)).square().mean()
        normalized = F.normalize(modal.float(), dim=-1)
        gram = normalized @ normalized.transpose(1, 2)
        gram_loss = (gram - 1.).square().mean()
        eye = torch.eye(len(core.MODALITIES), device=gram.device, dtype=gram.dtype)
        volume = (gram + core.volume_eps * eye).det().clamp_min(core.volume_eps ** 3).sqrt().mean()
        capacity = core._capacity_loss(descriptor)
        losses = {
            key: value * weight for key, value, weight in (
                ("common_compact", compact, core.compact_weight),
                ("common_capacity", capacity, core.capacity_weight),
                ("common_gram", gram_loss, core.gram_weight),
                ("common_volume", volume, core.volume_weight),
            ) if weight > 0.
        }
        fit_error = (observations - slots).square().mean(dim=(2, 3))
        statistics = {
            "volume_raw": volume.detach(),
            "jesd/reconstruction_raw": ((fit_error * present).sum() /
                                        present.sum().clamp_min(1)).detach(),
            "jesd/shared_code_norm": code.detach().norm(dim=-1).mean(),
        }
        return self.result_type(
            common_slots=slots.flatten(1, 2),
            common_descriptor=descriptor,
            modal_common_descriptors=modal,
            common_reconstruction=common,
            specific_residual=residual,
            losses=losses,
            statistics=statistics,
        )


class SpatialSlotDecomposition(SharedSpatialDecomposition):
    """Discriminate slots by projected, sample-relative cosine attention."""

    def __init__(self, core, result_type, rows, cols, *, regional=False):
        super().__init__(core, result_type, rows, cols)
        self.regional = regional
        if regional:
            if (core.num_slots, rows % 2, cols % 2) != (4, 0, 0):
                raise ValueError("Regional observations require four slots and an even patch grid.")
            row = torch.arange(rows, device=self.position.device)[:, None]
            col = torch.arange(cols, device=self.position.device)[None, :]
            quadrant = (2 * (row >= rows // 2).long() + (col >= cols // 2).long()).flatten()
            self.register_buffer("regions", torch.arange(4, device=quadrant.device)[:, None]
                                 .eq(quadrant), persistent=False)

    def observe(self, tokens, mask, text, index):
        if not self.regional:
            return super().observe(tokens, mask, text, index)
        core = self.core
        query = (core.semantic_queries + core.modality_position[index]).unsqueeze(0)
        query = query + core.text_projection(text).unsqueeze(1)
        normalized = core.token_norm(tokens).masked_fill(~mask.unsqueeze(-1), 0.)
        local = self.regions.unsqueeze(0) & mask[:, None]
        local = torch.where(local.any(dim=-1, keepdim=True), local, mask[:, None])
        empty = ~mask.any(dim=-1)
        local = local.clone()
        local[empty, :, 0] = True
        attention_mask = (~local).repeat_interleave(core.modal_cross_attention.num_heads, dim=0)
        observed, _ = core.modal_cross_attention(
            core.query_norm(query), normalized, normalized,
            attn_mask=attention_mask, need_weights=False,
        )
        candidate = query + observed.masked_fill(empty[:, None, None], 0.)
        return candidate + core.slot_ffn(candidate)

    def decode(self, query, slots):
        decoder = self.core.decoder_attention
        weights = decoder.in_proj_weight.chunk(3)
        biases = decoder.in_proj_bias.chunk(3)

        def project(x, index):
            merged = F.linear(x, weights[index], biases[index])
            return merged.unflatten(-1, (decoder.num_heads, -1)).transpose(1, 2)

        projected_query = project(query, 0)
        keys = project(slots, 1)
        values = project(slots, 2)
        projected_query = projected_query - projected_query.mean(dim=-2, keepdim=True)
        keys = keys - keys.mean(dim=-2, keepdim=True)
        projected_query = F.normalize(projected_query, dim=-1, eps=1e-4)
        keys = F.normalize(keys, dim=-1, eps=1e-4)
        attention = ((projected_query @ keys.transpose(-1, -2)) / 0.15).softmax(dim=-1)
        decoded = (attention @ values).transpose(1, 2).flatten(-2)
        return decoder.out_proj(decoded), attention

