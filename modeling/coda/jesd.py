from __future__ import annotations

from typing import Dict, Optional
import os

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .common_funnel import CommonFunnelOutput


class JointlyExplainableSemanticDecomposition(nn.Module):
    """Joint shared-code decomposition with modality observation dictionaries.

    The three modality-conditioned semantic slot banks are explained by one
    sample-specific latent code Z and three lightweight dictionaries D_m:

        Z* = argmin_Z sum_m ||Y_m - Z D_m||_F^2 + ridge ||Z||_F^2.

    Z* is solved analytically in every forward pass.  Common tokens are decoded
    from Z* D_m and modality-specific tokens are the exact residuals.
    """

    MODALITIES = ("rgb", "nir", "tir")

    def __init__(
        self,
        dim: int = 512,
        num_slots: int = 4,
        num_heads: int = 8,
        latent_dim: int = 64,
        adapter_rank: int = 8,
        ridge: float = 1e-2,
        compact_weight: float = 0.0,
        capacity_weight: float = 0.0,
        gram_weight: float = 0.0,
        volume_weight: float = 0.0,
        volume_eps: float = 1e-4,
        variance_target: float = 1.0,
    ) -> None:
        super().__init__()
        if latent_dim <= 0 or latent_dim > dim:
            raise ValueError(f"latent_dim must be in [1, {dim}], got {latent_dim}")
        if adapter_rank <= 0 or adapter_rank > latent_dim:
            raise ValueError(
                f"adapter_rank must be in [1, {latent_dim}], got {adapter_rank}"
            )

        self.dim = dim
        self.num_slots = num_slots
        self.latent_dim = latent_dim
        self.ridge = ridge
        self.code_mode = os.environ.get("JESD_CODE_MODE", "shared")
        if self.code_mode not in ("shared", "independent_same_ridge", "independent_penalty_matched"):
            raise ValueError(self.code_mode)
        self.compact_weight = compact_weight
        self.capacity_weight = capacity_weight
        self.gram_weight = gram_weight
        self.volume_weight = volume_weight
        self.volume_eps = volume_eps
        self.variance_target = variance_target

        # Shared semantic queries establish slot correspondence.  A small
        # modality embedding permits sensor-dependent observation without
        # changing the semantic slot identity.
        self.semantic_queries = nn.Parameter(torch.empty(num_slots, dim))
        self.modality_position = nn.Parameter(torch.empty(3, 1, dim))
        self.text_projection = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim, bias=False)
        )
        self.token_norm = nn.LayerNorm(dim)
        self.query_norm = nn.LayerNorm(dim)
        self.modal_cross_attention = nn.MultiheadAttention(
            dim, num_heads, batch_first=True
        )
        self.slot_ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

        # D_m = D_0 + A_m B_m.  The shared dictionary carries the common
        # observation structure; rank-limited updates model sensor deviations.
        self.shared_dictionary = nn.Parameter(torch.empty(latent_dim, dim))
        self.adapter_a = nn.Parameter(
            torch.empty(3, latent_dim, adapter_rank)
        )
        self.adapter_b = nn.Parameter(torch.zeros(3, adapter_rank, dim))

        self.decoder_attention = nn.MultiheadAttention(
            dim, num_heads, batch_first=True
        )
        self.output_norm = nn.LayerNorm(dim)

        nn.init.normal_(self.semantic_queries, std=0.02)
        nn.init.normal_(self.modality_position, std=0.02)
        nn.init.xavier_uniform_(self.text_projection[1].weight)
        nn.init.xavier_uniform_(self.shared_dictionary)
        nn.init.xavier_uniform_(self.adapter_a)

    def _modal_candidate(
        self, index: int, tokens: Tensor, text_global: Tensor,
        token_mask: Optional[Tensor] = None,
    ) -> Tensor:
        query = (
            self.semantic_queries.unsqueeze(0)
            + self.modality_position[index].unsqueeze(0)
            + self.text_projection(text_global).unsqueeze(1)
        ).expand(tokens.shape[0], -1, -1)
        normalized_tokens = self.token_norm(tokens)
        valid = tokens.abs().sum(dim=-1).ne(0) if token_mask is None else token_mask.bool().reshape(tokens.shape[:2])
        padding = None
        all_empty = ~valid.any(dim=1)
        if not bool(valid.all()):
            safe_valid = valid.clone()
            safe_valid[all_empty, 0] = True
            padding = ~safe_valid
            normalized_tokens = normalized_tokens.masked_fill(~valid.unsqueeze(-1), 0.)
        attended, _ = self.modal_cross_attention(
            self.query_norm(query),
            normalized_tokens,
            normalized_tokens,
            key_padding_mask=padding,
            need_weights=False,
        )
        attended = attended.masked_fill(all_empty[:, None, None], 0.)
        candidate = query + attended
        return candidate + self.slot_ffn(candidate)

    def _dictionaries(self) -> Tensor:
        delta = torch.matmul(self.adapter_a, self.adapter_b)
        dictionaries = self.shared_dictionary.unsqueeze(0) + delta
        # Row normalization removes the scale ambiguity between Z and D_m.
        return F.normalize(dictionaries, p=2, dim=-1)

    def _solve_shared_code(
        self, candidates: Tensor, dictionaries: Tensor
    ) -> Tensor:
        # candidates: [B, 3, K, D], dictionaries: [3, P, D]
        # CUDA's batched LU backend does not support fp16.  Explicitly leave
        # AMP for this small P x P solve, then restore the feature dtype.
        with torch.autocast(device_type=candidates.device.type, enabled=False):
            y = candidates.float()
            d = dictionaries.float()
            rhs = torch.einsum("bmkd,mpd->bkp", y, d)
            gram = torch.einsum("mpd,mqd->pq", d, d)
            eye = torch.eye(
                self.latent_dim, device=gram.device, dtype=gram.dtype
            )
            system = gram + self.ridge * eye
            z = torch.linalg.solve(
                system.unsqueeze(0).expand(y.shape[0], -1, -1),
                rhs.transpose(1, 2),
            ).transpose(1, 2)
        return z.to(dtype=candidates.dtype)

    def _solve_independent_codes(self, candidates: Tensor, dictionaries: Tensor) -> Tensor:
        with torch.autocast(device_type=candidates.device.type, enabled=False):
            y, d = candidates.float(), dictionaries.float()
            rhs = torch.einsum("bmkd,mpd->bmkp", y, d)
            gram = torch.einsum("mpd,mqd->mpq", d, d)
            factor = 1.0 / len(self.MODALITIES) if self.code_mode == "independent_penalty_matched" else 1.0
            eye = torch.eye(self.latent_dim, device=d.device, dtype=d.dtype)
            system = gram + self.ridge * factor * eye
            z = torch.linalg.solve(system.unsqueeze(0), rhs.transpose(-1, -2)).transpose(-1, -2)
        return z.to(dtype=candidates.dtype)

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
        candidate_list = [
            self._modal_candidate(i, token_map[name], text_map[name])
            for i, name in enumerate(self.MODALITIES)
        ]
        candidates = torch.stack(candidate_list, dim=1)
        dictionaries = self._dictionaries()
        if self.code_mode == "shared":
            shared_code = self._solve_shared_code(candidates, dictionaries)
            modal_common_slots = torch.einsum(
                "bkp,mpd->bmkd", shared_code, dictionaries
            )
        else:
            shared_code = self._solve_independent_codes(candidates, dictionaries)
            modal_common_slots = torch.einsum(
                "bmkp,mpd->bmkd", shared_code, dictionaries
            )

        reconstructions: Dict[str, Tensor] = {}
        residuals: Dict[str, Tensor] = {}
        modal_descriptors = []
        reconstruction_errors = []
        for index, name in enumerate(self.MODALITIES):
            slots = modal_common_slots[:, index]
            reconstruction, _ = self.decoder_attention(
                self.token_norm(token_map[name]),
                slots,
                slots,
                need_weights=False,
            )
            valid = token_map[name].abs().sum(dim=-1, keepdim=True).ne(0)
            reconstruction = reconstruction * valid.to(reconstruction.dtype)
            reconstructions[name] = reconstruction
            residuals[name] = token_map[name] - reconstruction
            modal_descriptors.append(self.output_norm(slots.mean(dim=1)))
            reconstruction_errors.append(
                (candidate_list[index] - slots).pow(2).mean()
            )

        modal_common_descriptors = torch.stack(modal_descriptors, dim=1)
        common_descriptor = self.output_norm(
            modal_common_descriptors.mean(dim=1)
        )
        common_slots = modal_common_slots.reshape(
            modal_common_slots.shape[0], 3 * self.num_slots, self.dim
        )

        compact = (
            modal_common_descriptors
            - modal_common_descriptors.mean(dim=1, keepdim=True)
        ).pow(2).mean()
        capacity = self._capacity_loss(common_descriptor)
        normalized_modal = F.normalize(
            modal_common_descriptors, p=2, dim=-1
        )
        gram_matrix = torch.bmm(
            normalized_modal, normalized_modal.transpose(1, 2)
        )
        gram_loss = (gram_matrix - torch.ones_like(gram_matrix)).pow(2).mean()
        volume_gram = gram_matrix.float()
        eye3 = torch.eye(
            3, device=volume_gram.device, dtype=volume_gram.dtype
        ).unsqueeze(0)
        volume = torch.sqrt(
            torch.linalg.det(volume_gram + self.volume_eps * eye3)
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
            "jesd/reconstruction_raw": torch.stack(
                reconstruction_errors
            ).mean().detach(),
            "jesd/shared_code_norm": shared_code.norm(
                dim=-1
            ).mean().detach(),
            "jesd/dictionary_delta_norm": (
                torch.matmul(self.adapter_a, self.adapter_b).norm()
            ).detach(),
            "common_norm": common_descriptor.norm(dim=-1).mean().detach(),
            **{
                f"specific_{name}_norm": residuals[name]
                .norm(dim=-1)
                .mean()
                .detach()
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
