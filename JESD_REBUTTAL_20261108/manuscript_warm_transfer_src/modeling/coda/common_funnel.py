from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class CommonFunnelOutput:
    common_slots: Tensor
    common_descriptor: Tensor
    modal_common_descriptors: Tensor
    common_reconstruction: Dict[str, Tensor]
    specific_residual: Dict[str, Tensor]
    losses: Dict[str, Tensor]
    statistics: Dict[str, Tensor]


class CommonSubspaceFunnel(nn.Module):
    """Text-conditioned funnel for a compact, non-collapsed common subspace."""

    MODALITIES = ("rgb", "nir", "tir")

    def __init__(
        self,
        dim: int = 512,
        num_slots: int = 1,
        num_heads: int = 8,
        compact_weight: float = 0.0,
        capacity_weight: float = 0.0,
        gram_weight: float = 0.0,
        volume_weight: float = 0.0,
        volume_eps: float = 1e-4,
        variance_target: float = 1.0,
    ) -> None:
        super().__init__()
        self.compact_weight = compact_weight
        self.capacity_weight = capacity_weight
        self.gram_weight = gram_weight
        self.volume_weight = volume_weight
        self.volume_eps = volume_eps
        self.variance_target = variance_target
        self.num_slots = num_slots

        self.empty_tokens = nn.Parameter(torch.empty(3, num_slots, dim))
        self.modality_position = nn.Parameter(torch.empty(3, 1, dim))
        self.text_projection = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim, bias=False)
        )
        self.token_norm = nn.LayerNorm(dim)
        self.query_norm = nn.LayerNorm(dim)
        self.modal_cross_attention = nn.MultiheadAttention(
            dim, num_heads, batch_first=True
        )
        self.common_interaction = nn.MultiheadAttention(
            dim, num_heads, batch_first=True
        )
        self.decoder_attention = nn.MultiheadAttention(
            dim, num_heads, batch_first=True
        )
        self.slot_ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.output_norm = nn.LayerNorm(dim)

        nn.init.normal_(self.empty_tokens, std=0.02)
        nn.init.normal_(self.modality_position, std=0.02)
        nn.init.xavier_uniform_(self.text_projection[1].weight)

    def _modal_candidate(
        self, index: int, tokens: Tensor, text_global: Tensor
    ) -> Tensor:
        query = (
            self.empty_tokens[index].unsqueeze(0)
            + self.modality_position[index].unsqueeze(0)
            + self.text_projection(text_global).unsqueeze(1)
        ).expand(tokens.shape[0], -1, -1)
        normalized_tokens = self.token_norm(tokens)
        attended, _ = self.modal_cross_attention(
            self.query_norm(query),
            normalized_tokens,
            normalized_tokens,
            need_weights=False,
        )
        candidate = query + attended
        return candidate + self.slot_ffn(candidate)

    def _capacity_loss(self, descriptor: Tensor) -> Tensor:
        if descriptor.shape[0] < 2:
            return descriptor.new_zeros(())
        centered = descriptor - descriptor.mean(dim=0, keepdim=True)
        std = torch.sqrt(centered.pow(2).mean(dim=0) + 1e-4)
        return torch.relu(self.variance_target - std).mean()

    def forward(
        self,
        rgb_tokens: Tensor,
        nir_tokens: Tensor,
        tir_tokens: Tensor,
        rgb_text_global: Tensor,
        nir_text_global: Tensor,
        tir_text_global: Tensor,
    ) -> CommonFunnelOutput:
        token_map = {"rgb": rgb_tokens, "nir": nir_tokens, "tir": tir_tokens}
        text_map = {
            "rgb": rgb_text_global,
            "nir": nir_text_global,
            "tir": tir_text_global,
        }
        candidates = [
            self._modal_candidate(i, token_map[name], text_map[name])
            for i, name in enumerate(self.MODALITIES)
        ]
        # Three modality-conditioned empty tokens become three candidate
        # common slots. Shared self-attention removes modality-local bias
        # without introducing another bank of learnable empty tokens.
        candidate_bank = torch.cat(candidates, dim=1)
        attended, _ = self.common_interaction(
            self.query_norm(candidate_bank),
            candidate_bank,
            candidate_bank,
            need_weights=False,
        )
        common_slots = candidate_bank + attended
        common_slots = common_slots + self.slot_ffn(common_slots)
        common_descriptor = self.output_norm(common_slots.mean(dim=1))
        # Keep three modality-conditioned Common descriptors for the
        # Common-to-DME route. Averaging is only used by the legacy branch.
        modal_common_descriptors = self.output_norm(
            common_slots.reshape(
                common_slots.shape[0], 3, self.num_slots, -1
            ).mean(dim=2)
        )

        reconstructions: Dict[str, Tensor] = {}
        residuals: Dict[str, Tensor] = {}
        for name in self.MODALITIES:
            reconstruction, _ = self.decoder_attention(
                self.token_norm(token_map[name]),
                common_slots,
                common_slots,
                need_weights=False,
            )
            reconstructions[name] = reconstruction
            residuals[name] = token_map[name] - reconstruction

        modal_descriptors = modal_common_descriptors
        compact = (
            modal_descriptors - modal_descriptors.mean(dim=1, keepdim=True)
        ).pow(2).mean()
        capacity = self._capacity_loss(common_descriptor)
        # Scale-invariant Gram alignment: the three modality-conditioned
        # candidates should point to the same identity-bearing subspace.
        normalized_modal = F.normalize(modal_descriptors, p=2, dim=-1)
        gram = torch.bmm(normalized_modal, normalized_modal.transpose(1, 2))
        gram_target = torch.ones_like(gram)
        gram_loss = (gram - gram_target).pow(2).mean()
        # Volume of the parallelepiped spanned by the three normalized
        # Common vectors. Minimizing it encourages a shared subspace.
        volume_gram = gram.float()
        eye = torch.eye(
            3, device=volume_gram.device, dtype=volume_gram.dtype
        ).unsqueeze(0)
        volume = torch.sqrt(
            torch.linalg.det(volume_gram + self.volume_eps * eye)
            .clamp_min(self.volume_eps ** 3)
        ).mean()
        losses: Dict[str, Tensor] = {}
        if self.compact_weight > 0.0:
            losses["common_compact"] = compact * self.compact_weight
        if self.capacity_weight > 0.0:
            losses["common_capacity"] = capacity * self.capacity_weight
        if self.gram_weight > 0.0:
            losses["common_gram"] = gram_loss * self.gram_weight
        if self.volume_weight > 0.0:
            losses["common_volume"] = volume * self.volume_weight

        statistics = {
            "compact_raw": compact.detach(),
            "capacity_raw": capacity.detach(),
            "gram_raw": gram_loss.detach(),
            "volume_raw": volume.detach(),
            "common_norm": common_descriptor.norm(dim=-1).mean().detach(),
            **{
                f"specific_{name}_norm": residuals[name].norm(dim=-1).mean().detach()
                for name in self.MODALITIES
            },
        }
        return CommonFunnelOutput(
            common_slots=common_slots,
            common_descriptor=common_descriptor,
            modal_common_descriptors=modal_common_descriptors,
            common_reconstruction=reconstructions,
            specific_residual=residuals,
            losses=losses,
            statistics=statistics,
        )
