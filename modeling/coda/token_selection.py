from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class TokenSelectionOutput:
    rgb: Tensor
    nir: Tensor
    tir: Tensor
    masks: Dict[str, Tensor]
    intra_scores: Dict[str, Tensor]
    inter_scores: Dict[str, Tensor]
    statistics: Dict[str, Tensor]


class LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class TokenSelection(nn.Module):
    def __init__(self, dim: int, k: int = 112):
        super().__init__()
        self.dim = dim
        self.k1 = k
        self.k2 = 2 * k
        self.W_q = nn.Linear(dim, dim)
        self.W_k = nn.Linear(dim, dim)

    def intra_modal_token_selection(self, rgb_patches, nir_patches, tir_patches, rgb_global, nir_global, tir_global):
        batch_size = rgb_patches.size(0)
        rgb_scores = F.softmax(torch.bmm(rgb_global.unsqueeze(1), rgb_patches.transpose(1, 2)) / math.sqrt(self.dim), dim=-1).squeeze(1)
        nir_scores = F.softmax(torch.bmm(nir_global.unsqueeze(1), nir_patches.transpose(1, 2)) / math.sqrt(self.dim), dim=-1).squeeze(1)
        tir_scores = F.softmax(torch.bmm(tir_global.unsqueeze(1), tir_patches.transpose(1, 2)) / math.sqrt(self.dim), dim=-1).squeeze(1)
        _, rgb_idx = torch.topk(rgb_scores, min(self.k1, rgb_scores.size(1)), dim=1)
        _, nir_idx = torch.topk(nir_scores, min(self.k1, nir_scores.size(1)), dim=1)
        _, tir_idx = torch.topk(tir_scores, min(self.k1, tir_scores.size(1)), dim=1)
        rgb_mask = torch.zeros(batch_size, rgb_patches.size(1), device=rgb_patches.device)
        nir_mask = torch.zeros(batch_size, nir_patches.size(1), device=nir_patches.device)
        tir_mask = torch.zeros(batch_size, tir_patches.size(1), device=tir_patches.device)
        for i in range(batch_size):
            rgb_mask[i, rgb_idx[i]] = 1
            nir_mask[i, nir_idx[i]] = 1
            tir_mask[i, tir_idx[i]] = 1
        return rgb_mask.unsqueeze(-1), nir_mask.unsqueeze(-1), tir_mask.unsqueeze(-1)

    def inter_modal_token_selection(self, rgb_patches, nir_patches, tir_patches, rgb_global, nir_global, tir_global):
        bs = rgb_patches.size(0)
        nr, nn_ = rgb_patches.size(1), nir_patches.size(1)
        q = torch.stack([rgb_global, nir_global, tir_global], dim=1)
        k = torch.cat([rgb_patches, nir_patches, tir_patches], dim=1)
        q, k = self.W_q(q), self.W_k(k)
        s = F.softmax(torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.dim), dim=2)

        rs = torch.cat([s[:, 0, nr:nr+nn_], s[:, 0, nr+nn_:]], dim=1)
        ns = torch.cat([s[:, 1, :nr], s[:, 1, nr+nn_:]], dim=1)
        ts = torch.cat([s[:, 2, :nr], s[:, 2, nr:nr+nn_]], dim=1)

        _, ri = torch.topk(rs, min(self.k2, rs.size(1)), dim=1)
        _, ni = torch.topk(ns, min(self.k2, ns.size(1)), dim=1)
        _, ti = torch.topk(ts, min(self.k2, ts.size(1)), dim=1)

        rm = torch.zeros(bs, nr, device=rgb_patches.device)
        nm = torch.zeros(bs, nn_, device=nir_patches.device)
        tm = torch.zeros(bs, tir_patches.size(1), device=tir_patches.device)

        for i in range(bs):
            nsel = ri[i] < nn_; tsel = ~nsel
            if nsel.any(): nm[i, ri[i][nsel]] = 1
            if tsel.any(): tm[i, ri[i][tsel] - nn_] = 1

            nsel2 = ni[i] < nr; tsel2 = ~nsel2
            if nsel2.any(): rm[i, ni[i][nsel2]] = 1
            if tsel2.any(): tm[i, ni[i][tsel2] - nr] = 1

            rsel = ti[i] < nr; nsel3 = ~rsel
            if rsel.any(): rm[i, ti[i][rsel]] = 1
            if nsel3.any(): nm[i, ti[i][nsel3] - nr] = 1

        return rm.unsqueeze(-1), nm.unsqueeze(-1), tm.unsqueeze(-1)

    def forward(self, rgb_patches, nir_patches, tir_patches, rgb_global, nir_global, tir_global):
        # A non-positive budget disables selection while preserving the grid.
        if self.k1 <= 0:
            return rgb_patches, nir_patches, tir_patches
        rc, nc, tc = self.inter_modal_token_selection(rgb_patches, nir_patches, tir_patches, rgb_global, nir_global, tir_global)
        ri, ni, ti = self.intra_modal_token_selection(rgb_patches, nir_patches, tir_patches, rgb_global, nir_global, tir_global)
        rm = (rc + ri > 0).float()
        nm = (nc + ni > 0).float()
        tm_ = (tc + ti > 0).float()
        return rgb_patches * rm, nir_patches * nm, tir_patches * tm_


@dataclass
class SoftModulationOutput:
    rgb: Tensor
    nir: Tensor
    tir: Tensor
    weights: Dict[str, Tensor]
    statistics: Dict[str, Tensor]


class SoftTokenModulation(nn.Module):
    """
    STMI-inspired soft token denoising without external segmentation masks.

    Intra-modal, inter-modal and text-conditioned identity scores are fused
    into a continuous confidence. All tokens are retained and modulated
    around weight 1: important tokens are enhanced while likely noise is
    suppressed but never set to zero.
    """

    MODALITIES = ("rgb", "nir", "tir")

    def __init__(
        self,
        dim: int,
        temperature: float = 0.5,
        enhance_init: float = 0.10,
        suppress_init: float = 0.10,
        min_weight: float = 0.20,
    ) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        if not 0.0 < min_weight <= 1.0:
            raise ValueError("min_weight must be in (0, 1].")

        self.dim = dim
        self.temperature = temperature
        self.min_weight = min_weight
        self.score_logits = nn.Parameter(torch.zeros(3))
        self.enhance_raw = nn.Parameter(
            torch.tensor(self._inverse_softplus(enhance_init))
        )
        self.suppress_raw = nn.Parameter(
            torch.tensor(self._inverse_softplus(suppress_init))
        )
        self.query_projection = nn.Linear(dim, dim, bias=False)
        self.key_projection = nn.Linear(dim, dim, bias=False)
        self.token_norm = nn.LayerNorm(dim)
        self.global_norm = nn.LayerNorm(dim)
        self.text_norm = nn.LayerNorm(dim)

        nn.init.eye_(self.query_projection.weight)
        nn.init.eye_(self.key_projection.weight)

    @staticmethod
    def _inverse_softplus(value: float) -> float:
        return math.log(math.expm1(value))

    @staticmethod
    def _standardize(score: Tensor) -> Tensor:
        mean = score.mean(dim=1, keepdim=True)
        std = score.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
        return (score - mean) / std

    def _cosine_score(self, query: Tensor, tokens: Tensor) -> Tensor:
        query = F.normalize(query, p=2, dim=-1)
        tokens = F.normalize(tokens, p=2, dim=-1)
        return torch.einsum("bc,bnc->bn", query, tokens)

    def forward(
        self,
        rgb_tokens: Tensor,
        nir_tokens: Tensor,
        tir_tokens: Tensor,
        rgb_global: Tensor,
        nir_global: Tensor,
        tir_global: Tensor,
        rgb_text_global: Tensor,
        nir_text_global: Tensor,
        tir_text_global: Tensor,
    ) -> SoftModulationOutput:
        tokens = {
            "rgb": rgb_tokens,
            "nir": nir_tokens,
            "tir": tir_tokens,
        }
        globals_ = {
            "rgb": rgb_global,
            "nir": nir_global,
            "tir": tir_global,
        }
        texts = {
            "rgb": rgb_text_global,
            "nir": nir_text_global,
            "tir": tir_text_global,
        }

        normalized_tokens = {
            name: self.token_norm(value)
            for name, value in tokens.items()
        }
        projected_tokens = {
            name: self.key_projection(value)
            for name, value in normalized_tokens.items()
        }
        normalized_globals = {
            name: self.global_norm(value)
            for name, value in globals_.items()
        }
        normalized_texts = {
            name: self.text_norm(value)
            for name, value in texts.items()
        }

        score_mix = F.softmax(self.score_logits, dim=0)
        enhance = F.softplus(self.enhance_raw)
        suppress = F.softplus(self.suppress_raw)

        modulated: Dict[str, Tensor] = {}
        weights: Dict[str, Tensor] = {}
        statistics: Dict[str, Tensor] = {}

        for name in self.MODALITIES:
            other_names = [
                other for other in self.MODALITIES if other != name
            ]
            intra = self._cosine_score(
                self.query_projection(normalized_globals[name]),
                projected_tokens[name],
            )
            inter_queries = torch.stack(
                [
                    self.query_projection(normalized_globals[other])
                    for other in other_names
                ],
                dim=1,
            ).mean(dim=1)
            inter = self._cosine_score(
                inter_queries,
                projected_tokens[name],
            )
            text = self._cosine_score(
                self.query_projection(normalized_texts[name]),
                projected_tokens[name],
            )

            fused_score = (
                score_mix[0] * self._standardize(intra)
                + score_mix[1] * self._standardize(inter)
                + score_mix[2] * self._standardize(text)
            )
            confidence = torch.sigmoid(
                fused_score / self.temperature
            )
            weight = (
                1.0
                + enhance * confidence
                - suppress * (1.0 - confidence)
            ).clamp_min(self.min_weight)

            weights[name] = weight
            modulated[name] = tokens[name] * weight.unsqueeze(-1)
            statistics[f"{name}_weight_mean"] = weight.mean().detach()
            statistics[f"{name}_weight_min"] = weight.min().detach()
            statistics[f"{name}_weight_max"] = weight.max().detach()
            statistics[f"{name}_confidence_mean"] = (
                confidence.mean().detach()
            )

        statistics["enhance_strength"] = enhance.detach()
        statistics["suppress_strength"] = suppress.detach()
        statistics["score_weight_intra"] = score_mix[0].detach()
        statistics["score_weight_inter"] = score_mix[1].detach()
        statistics["score_weight_text"] = score_mix[2].detach()

        return SoftModulationOutput(
            rgb=modulated["rgb"],
            nir=modulated["nir"],
            tir=modulated["tir"],
            weights=weights,
            statistics=statistics,
        )


class ModalInteractive(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dim, 2*dim), nn.GELU(), nn.Linear(2*dim, dim))
        self.norm1 = LayerNorm(dim)
        self.norm2 = LayerNorm(dim)
        self.fp32_fallback_count = 0

    def forward(self, rgb_sel, nir_sel, tir_sel, rgb_g, nir_g, tir_g):
        q = torch.stack([rgb_g, nir_g, tir_g], dim=1)
        kv = torch.cat([rgb_sel, nir_sel, tir_sel], dim=1)
        a, _ = self.cross_attn(q, kv, kv)
        if not bool(torch.isfinite(a).all()):
            # Preserve the original finite AMP path exactly. Large sampled
            # features can overflow the downstream attention's fp16 logits;
            # retry this attention in fp32 before residual normalization.
            if not bool(torch.isfinite(q).all() and torch.isfinite(kv).all()):
                raise FloatingPointError('ModalInteractive received nonfinite input')
            with torch.autocast(device_type=q.device.type, enabled=False):
                a, _ = self.cross_attn(q.float(), kv.float(), kv.float())
            if not bool(torch.isfinite(a).all()):
                raise FloatingPointError('ModalInteractive remains nonfinite in fp32')
            self.fp32_fallback_count += 1
        a = self.norm1(q + a)
        f = self.ffn(a)
        f = self.norm2(a + f)
        return torch.cat([f[:, 0], f[:, 1], f[:, 2]], dim=1)


class SelectInteractiveModule(nn.Module):
    def __init__(self, dim: int, k: int = 112):
        super().__init__()
        self.token_selection = TokenSelection(dim, k)
        self.modal_interactive = ModalInteractive(dim, 8)

    def forward(self, rgb_p, nir_p, tir_p, rgb_g, nir_g, tir_g):
        rs, ns, ts = self.token_selection(rgb_p, nir_p, tir_p, rgb_g, nir_g, tir_g)
        return self.modal_interactive(rs, ns, ts, rgb_g, nir_g, tir_g)


class SelectiveTokenSelection(nn.Module):
    MODALITIES = ("rgb", "nir", "tir")
    def __init__(self, feature_dim, intra_topk=80, inter_topk=80, selection_mode="residual", residual_ratio=0.1, normalize_features=True, attention_temperature=1.0):
        super().__init__()
        self.feature_dim = feature_dim
        self.intra_topk = intra_topk
        self.inter_topk = inter_topk
        self.selection_mode = selection_mode
        self.residual_ratio = residual_ratio
        self.normalize_features = normalize_features
        self.attention_temperature = attention_temperature
        self.W_q = nn.Linear(feature_dim, feature_dim)
        self.W_k = nn.Linear(feature_dim, feature_dim)
        self.cls_norm = nn.LayerNorm(feature_dim)
        self.patch_norm = nn.LayerNorm(feature_dim)

    def _prepare_features(self, c, p):
        c = self.cls_norm(c); p = self.patch_norm(p)
        if self.normalize_features:
            c = F.normalize(c, p=2, dim=-1); p = F.normalize(p, p=2, dim=-1)
        return c, p

    def _intra_modal_scores(self, ct, pt):
        c, p = self._prepare_features(ct, pt)
        return F.softmax(torch.einsum("bc,bnc->bn", c, p) / self.attention_temperature, dim=-1)

    def _inter_modal_scores(self, ct, pt):
        B, N, C = pt["rgb"].shape
        q = torch.stack([self.cls_norm(ct[m]) for m in self.MODALITIES], dim=1)
        k = torch.cat([self.patch_norm(pt[m]) for m in self.MODALITIES], dim=1)
        if self.normalize_features:
            q = F.normalize(q, p=2, dim=-1); k = F.normalize(k, p=2, dim=-1)
        q, k = self.W_q(q), self.W_k(k)
        s = F.softmax(torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.feature_dim), dim=2)
        n0, t0 = N, 2*N
        return {
            "rgb": torch.stack([s[:,1,:n0], s[:,2,:n0]], dim=0).mean(0) / self.attention_temperature,
            "nir": torch.stack([s[:,0,n0:t0], s[:,2,n0:t0]], dim=0).mean(0) / self.attention_temperature,
            "tir": torch.stack([s[:,0,t0:], s[:,1,t0:]], dim=0).mean(0) / self.attention_temperature,
        }

    @staticmethod
    def _topk_mask(s, k_):
        _, ix = torch.topk(s, min(k_, s.size(1)), dim=1)
        return torch.zeros_like(s).scatter_(1, ix, 1.0)

    @staticmethod
    def _union_masks(a, b):
        return torch.maximum(a, b)

    def _apply_selection(self, pt, m):
        w = m if self.selection_mode == "hard" else self.residual_ratio + (1 - self.residual_ratio) * m
        return pt * w.unsqueeze(-1)

    @staticmethod
    def _compute_statistics(ms, ims, ers):
        with torch.no_grad():
            st = {}
            for md in ("rgb","nir","tir"):
                st[f"{md}_intra_ratio"] = ims[md].mean().detach()
                st[f"{md}_inter_ratio"] = ers[md].mean().detach()
                st[f"{md}_union_ratio"] = ms[md].mean().detach()
            st["mean_union_ratio"] = torch.stack([ms[m].mean() for m in ("rgb","nir","tir")]).mean().detach()
        return st

    def forward(self, rgb_cls, nir_cls, tir_cls, rgb_patch, nir_patch, tir_patch):
        ct = {"rgb": rgb_cls, "nir": nir_cls, "tir": tir_cls}
        pt = {"rgb": rgb_patch, "nir": nir_patch, "tir": tir_patch}
        isc = {m: self._intra_modal_scores(ct[m], pt[m]) for m in self.MODALITIES}
        esc = self._inter_modal_scores(ct, pt)
        ims = {m: self._topk_mask(isc[m], self.intra_topk) for m in self.MODALITIES}
        ems = {m: self._topk_mask(esc[m], self.inter_topk) for m in self.MODALITIES}
        fms = {m: self._union_masks(ims[m], ems[m]) for m in self.MODALITIES}
        st = {m: self._apply_selection(pt[m], fms[m]) for m in self.MODALITIES}
        stats = self._compute_statistics(fms, ims, ems)
        return TokenSelectionOutput(rgb=st["rgb"], nir=st["nir"], tir=st["tir"], masks=fms, intra_scores=isc, inter_scores=esc, statistics=stats)



class CrossModalDeformableFusion(nn.Module):
    """CDA-style cross-modal deformable fusion with three experts.

    Three experts, each using one modality as query:
    1. ONE shared offset network (from ALL modalities) -> shared sampling grid
    2. Sample ALL 3 modalities at those offset positions
    3. For each expert: Q from query modality, K/V from all sampled features
    4. Cross-modal attention: softmax(Q*K/sqrt(d)) * V + residual

    Replaces the incorrect per-modality self-sampling DeformableFusionModule.
    Inspired by IDEA's CDA (DAttentionBaseline).
    """

    def __init__(self, dim: int, output_dim: int, max_offset: float = 2.0, keep_tokens: bool = True):
        super().__init__()
        self.dim = dim
        self.output_dim = output_dim
        self.max_offset = max_offset
        self.keep_tokens = keep_tokens
        self.scale = dim ** -0.5

        MODALITIES = ["rgb", "nir", "tir"]

        # Shared offset network (from original CDA's off_set_shared)
        self.offset_conv = nn.Sequential(
            nn.Conv2d(3 * dim, dim, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1, groups=min(dim, 32)),
            nn.GELU(),
            nn.Conv2d(dim, 2, 1, 1, 0, bias=False),
        )
        nn.init.zeros_(self.offset_conv[-1].weight)

        # Q projections - one per modality expert
        self.proj_q = nn.ModuleDict({
            m: nn.Conv2d(dim, dim, 1) for m in MODALITIES
        })

        # Shared K/V projections
        self.proj_k = nn.Conv2d(dim, dim, 1)
        self.proj_v = nn.Conv2d(dim, dim, 1)

        # Output projections - one per modality
        self.proj_out = nn.ModuleDict({
            m: nn.Conv2d(dim, dim, 1) for m in MODALITIES
        })

        # Dropout
        self.proj_drop = nn.Dropout(0.0)
        self.attn_drop = nn.Dropout(0.0)

        # Output dimension projection
        if dim != output_dim:
            self.output_proj = nn.Linear(dim, output_dim)
        else:
            self.output_proj = nn.Identity()

    def forward(self, rgb_tokens, nir_tokens, tir_tokens, spatial_size):
        B, N, D = rgb_tokens.shape
        H, W = spatial_size
        assert N == H * W, f"Expected {H * W} spatial tokens, got {N}"

        rgb = rgb_tokens.transpose(1, 2).view(B, D, H, W).contiguous()
        nir = nir_tokens.transpose(1, 2).view(B, D, H, W).contiguous()
        tir = tir_tokens.transpose(1, 2).view(B, D, H, W).contiguous()

        # Reference grid normalized to [-1, 1]
        grid_y = torch.linspace(-1.0, 1.0, H, device=rgb_tokens.device, dtype=rgb_tokens.dtype)
        grid_x = torch.linspace(-1.0, 1.0, W, device=rgb_tokens.device, dtype=rgb_tokens.dtype)
        ref_y, ref_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
        reference = torch.stack([ref_y, ref_x], dim=-1)
        reference = reference.unsqueeze(0).expand(B, -1, -1, -1)

        # Step 1: Compute shared offset from ALL modalities
        data = torch.cat([rgb, nir, tir], dim=1)
        offset = self.offset_conv(data)
        offset = torch.tanh(offset) * self.max_offset
        offset = offset.permute(0, 2, 3, 1)

        sampling_grid = reference + offset
        sampling_grid = sampling_grid.flip(-1)
        sampling_grid = sampling_grid.clamp(-1.0, 1.0)

        # Step 2: Sample ALL THREE modalities at same offset positions
        sampled_rgb = F.grid_sample(
            rgb, sampling_grid, mode="bilinear", padding_mode="border", align_corners=True,
        )
        sampled_nir = F.grid_sample(
            nir, sampling_grid, mode="bilinear", padding_mode="border", align_corners=True,
        )
        sampled_tir = F.grid_sample(
            tir, sampling_grid, mode="bilinear", padding_mode="border", align_corners=True,
        )

        # Concatenate as key/value bank: [B, D, 3*N] -> unsqueeze -> [B, D, 1, 3*N] for Conv2d
        sampled = torch.cat([
            sampled_rgb.reshape(B, D, N),
            sampled_nir.reshape(B, D, N),
            sampled_tir.reshape(B, D, N),
        ], dim=2).unsqueeze(2)  # [B, D, 1, 3*N]

        # Shared K/V (computed once)
        # [B, D, 1, 3*N]; squeeze back to [B, D, 3*N] for attention
        k = self.proj_k(sampled)
        k = k.reshape(B, D, -1)  # [B, D, 3*N]
        v = self.proj_v(sampled)
        v = v.reshape(B, D, -1)  # [B, D, 3*N]

        # Step 3: Three experts - each modality as query
        outputs = {}
        for mod_name, mod_tensor in [("rgb", rgb), ("nir", nir), ("tir", tir)]:
            q = self.proj_q[mod_name](mod_tensor)
            q = q.reshape(B, D, N)

            # Unscaled QK products can exceed fp16 range even when the scaled
            # logits and the final attention output are finite. Keep the dot
            # product, softmax and weighted reduction in fp32 under AMP.
            with torch.autocast(device_type=q.device.type, enabled=False):
                attn = torch.bmm(q.float().transpose(1, 2), k.float()) * self.scale
                attn = F.softmax(attn, dim=-1)
                attn = self.attn_drop(attn)
                out = torch.bmm(attn, v.float().transpose(1, 2))
            out = out.to(dtype=q.dtype)
            out = out.transpose(1, 2).reshape(B, D, H, W)

            out = self.proj_out[mod_name](out)
            out = self.proj_drop(out)
            out = mod_tensor + out

            outputs[mod_name] = out.reshape(B, D, N).transpose(1, 2)

        # Step 4: Output projection
        rgb_out = self.output_proj(outputs["rgb"])
        nir_out = self.output_proj(outputs["nir"])
        tir_out = self.output_proj(outputs["tir"])

        return rgb_out, nir_out, tir_out

# Alias for backward compatibility
DeformableFusionModule = CrossModalDeformableFusion
