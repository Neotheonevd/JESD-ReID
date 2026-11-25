from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .allocation import SplitFeature


@dataclass
class MoEOutput:
    """
    Output of dynamic deformable expert aggregation.

    Attributes:
        feature:
            Final dynamically aggregated feature, shape [B, output_dim].

        expert_features:
            Output of every expert, shape [B, K, output_dim].

        routing_weights:
            Routing probabilities, shape [B, K].

        losses:
            Optional routing regularization losses.

        statistics:
            Detached diagnostic values.
    """

    feature: Tensor
    expert_features: Tensor
    routing_weights: Tensor
    losses: Dict[str, Tensor]
    statistics: Dict[str, Tensor]


class DeformableTokenExpert(nn.Module):
    """
    One deformable expert.

    For every modality:

        common/specific tokens
                ↓
        channel fusion
                ↓
        reshape into spatial feature map
                ↓
        predict spatial offsets
                ↓
        deformable sampling
                ↓
        global pooling and projection

    The three modality-level expert features are concatenated to form
    one expert output.
    """

    MODALITIES = ("rgb", "nir", "tir")

    def __init__(
        self,
        feature_dim: int,
        modality_output_dim: int = 512,
        offset_hidden_dim: Optional[int] = None,
        max_offset: float = 2.0,
        dropout: float = 0.0,
        share_modality_refiner: bool = False,
    ) -> None:
        super().__init__()

        if feature_dim <= 0:
            raise ValueError(
                f"feature_dim must be positive, got {feature_dim}."
            )

        if modality_output_dim <= 0:
            raise ValueError(
                "modality_output_dim must be positive, "
                f"got {modality_output_dim}."
            )

        if max_offset < 0.0:
            raise ValueError(
                f"max_offset must be non-negative, got {max_offset}."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                f"dropout must be in [0, 1), got {dropout}."
            )

        hidden_dim = offset_hidden_dim or max(feature_dim // 4, 64)

        self.feature_dim = feature_dim
        self.modality_output_dim = modality_output_dim
        self.max_offset = max_offset
        self.share_modality_refiner = share_modality_refiner

        # Fuse common and specific channels for each token.
        self.common_specific_fusion = nn.Sequential(
            nn.LayerNorm(feature_dim * 2),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.GELU(),
        )

        # CDA-style cross-modal deformable attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=8,
            batch_first=True,
            dropout=dropout,
        )

        if share_modality_refiner:
            shared_offset = self._build_offset_network(
                feature_dim=feature_dim,
                hidden_dim=hidden_dim,
            )

            shared_projection = self._build_output_projection(
                feature_dim=feature_dim,
                output_dim=modality_output_dim,
                dropout=dropout,
            )

            self.offset_networks = nn.ModuleDict({
                modality: shared_offset
                for modality in self.MODALITIES
            })

            self.output_projections = nn.ModuleDict({
                modality: shared_projection
                for modality in self.MODALITIES
            })

        else:
            self.offset_networks = nn.ModuleDict({
                modality: self._build_offset_network(
                    feature_dim=feature_dim,
                    hidden_dim=hidden_dim,
                )
                for modality in self.MODALITIES
            })

            self.output_projections = nn.ModuleDict({
                modality: self._build_output_projection(
                    feature_dim=feature_dim,
                    output_dim=modality_output_dim,
                    dropout=dropout,
                )
                for modality in self.MODALITIES
            })

        self.reset_parameters()

    @staticmethod
    def _build_offset_network(
        feature_dim: int,
        hidden_dim: int,
    ) -> nn.Module:
        """
        Predict horizontal and vertical offsets for every spatial token.
        """
        return nn.Sequential(
            nn.Conv2d(
                feature_dim,
                hidden_dim,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(
                num_groups=1,
                num_channels=hidden_dim,
            ),
            nn.GELU(),
            nn.Conv2d(
                hidden_dim,
                2,
                kernel_size=3,
                padding=1,
                bias=True,
            ),
        )

    @staticmethod
    def _build_output_projection(
        feature_dim: int,
        output_dim: int,
        dropout: float,
    ) -> nn.Module:
        return nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def reset_parameters(self) -> None:
        """
        Initialize offset prediction close to zero.

        At the beginning of training, deformable sampling is therefore
        approximately equivalent to ordinary spatial sampling.
        """
        visited = set()

        for offset_network in self.offset_networks.values():
            if id(offset_network) in visited:
                continue

            visited.add(id(offset_network))

            final_conv = offset_network[-1]

            if isinstance(final_conv, nn.Conv2d):
                nn.init.zeros_(final_conv.weight)

                if final_conv.bias is not None:
                    nn.init.zeros_(final_conv.bias)

    @staticmethod
    def _validate_split(
        modality: str,
        split_feature: SplitFeature,
    ) -> None:
        if not isinstance(split_feature, SplitFeature):
            raise TypeError(
                f"{modality} must be SplitFeature, "
                f"got {type(split_feature)}."
            )

        if split_feature.common.ndim != 3:
            raise ValueError(
                f"{modality}.common must have shape [B, N, C], "
                f"got {tuple(split_feature.common.shape)}."
            )

        if split_feature.specific.shape != split_feature.common.shape:
            raise ValueError(
                f"{modality}.common and {modality}.specific "
                "must have identical shapes."
            )

    @staticmethod
    def _make_reference_grid(
        batch_size: int,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """
        Build normalized grid coordinates for grid_sample.

        Returns:
            Tensor with shape [B, H, W, 2].
        """
        y = torch.linspace(
            -1.0,
            1.0,
            steps=height,
            device=device,
            dtype=dtype,
        )

        x = torch.linspace(
            -1.0,
            1.0,
            steps=width,
            device=device,
            dtype=dtype,
        )

        grid_y, grid_x = torch.meshgrid(
            y,
            x,
            indexing="ij",
        )

        grid = torch.stack(
            [grid_x, grid_y],
            dim=-1,
        )

        return grid.unsqueeze(0).expand(
            batch_size,
            -1,
            -1,
            -1,
        )

    @staticmethod
    def _normalize_offsets(
        offsets: Tensor,
        height: int,
        width: int,
    ) -> Tensor:
        """
        Convert offsets measured approximately in pixels into normalized
        grid_sample coordinates.

        Args:
            offsets:
                Shape [B, 2, H, W].

        Returns:
            Shape [B, H, W, 2].
        """
        offset_x = offsets[:, 0]
        offset_y = offsets[:, 1]

        x_scale = 2.0 / max(width - 1, 1)
        y_scale = 2.0 / max(height - 1, 1)

        normalized_x = offset_x * x_scale
        normalized_y = offset_y * y_scale

        return torch.stack(
            [normalized_x, normalized_y],
            dim=-1,
        )

    def _fuse_split_tokens(
        self,
        split_feature: SplitFeature,
    ) -> Tensor:
        """
        Fuse common and specific representations while preserving tokens.

        Returns:
            Tensor [B, N, C].
        """
        combined = torch.cat(
            [
                split_feature.common,
                split_feature.specific,
            ],
            dim=-1,
        )

        fused = self.common_specific_fusion(combined)

        # Residual connection preserves the complete allocated feature.
        return fused + split_feature.common

    def _deformable_sample(
        self,
        modality: str,
        split_feature: SplitFeature,
        spatial_size: Tuple[int, int],
    ) -> Tuple[Tensor, Tensor]:
        """
        Deformably sample one modality (CDA-style).

        Returns:
            refined_map:
                Shape [B, C, H, W] after deformable sampling + residual.
            offsets:
                Raw predicted offsets, shape [B, 2, H, W].
        """
        height, width = spatial_size

        tokens = self._fuse_split_tokens(split_feature)

        batch_size, num_tokens, channels = tokens.shape

        if channels != self.feature_dim:
            raise ValueError(
                f"Expected feature dimension {self.feature_dim}, "
                f"but received {channels}."
            )

        if num_tokens != height * width:
            raise ValueError(
                "Token number must equal height * width. "
                f"Received N={num_tokens}, H={height}, W={width}, "
                f"H*W={height * width}."
            )

        feature_map = tokens.transpose(1, 2).reshape(
            batch_size,
            channels,
            height,
            width,
        )

        raw_offsets = self.offset_networks[modality](
            feature_map
        )

        bounded_offsets = torch.tanh(
            raw_offsets
        ) * self.max_offset

        reference_grid = self._make_reference_grid(
            batch_size=batch_size,
            height=height,
            width=width,
            device=feature_map.device,
            dtype=feature_map.dtype,
        )

        normalized_offsets = self._normalize_offsets(
            offsets=bounded_offsets,
            height=height,
            width=width,
        )

        sampling_grid = (
            reference_grid + normalized_offsets
        ).clamp(-1.0, 1.0)

        sampled_map = F.grid_sample(
            input=feature_map,
            grid=sampling_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

        # Preserve the original feature and add deformable refinement.
        refined_map = feature_map + sampled_map

        return refined_map, bounded_offsets

    def forward(
        self,
        rgb: SplitFeature,
        nir: SplitFeature,
        tir: SplitFeature,
        rgb_cls: Tensor,
        nir_cls: Tensor,
        tir_cls: Tensor,
        spatial_size: Tuple[int, int],
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        CDA-style: deformable sample -> cross-modal attention -> project.

        Args:
            rgb, nir, tir:        Allocation outputs (SplitFeature).
            rgb_cls, nir_cls, tir_cls:  CLS/global features [B, D].
            spatial_size:         Patch-grid size (H, W).

        Returns:
            expert_feature:  [B, 3 * modality_output_dim].
            offsets:         Per-modality offset maps.
        """
        self._validate_split("rgb", rgb)
        self._validate_split("nir", nir)
        self._validate_split("tir", tir)

        split_features = {
            "rgb": rgb,
            "nir": nir,
            "tir": tir,
        }

        # ---- 1. Deformable sample each modality ----
        modality_maps: Dict[str, Tensor] = {}
        offsets: Dict[str, Tensor] = {}

        for modality in self.MODALITIES:
            sampled_map, modality_offset = self._deformable_sample(
                modality=modality,
                split_feature=split_features[modality],
                spatial_size=spatial_size,
            )
            modality_maps[modality] = sampled_map  # [B, C, H, W]
            offsets[modality] = modality_offset

        # ---- 2. Cross-modal attention (CDA-style) ----
        B, C, H, W = next(iter(modality_maps.values())).shape

        # Q = CLS tokens [B, 3, C]
        cls_tokens = torch.stack([rgb_cls, nir_cls, tir_cls], dim=1)

        # KV = concat of all sampled maps [B, 3*N, C]
        all_sampled = torch.cat([
            modality_maps[m].reshape(B, C, -1).transpose(1, 2)
            for m in self.MODALITIES
        ], dim=1)

        attended, _ = self.cross_attn(cls_tokens, all_sampled, all_sampled)

        # ---- 3. Project per modality and concatenate ----
        rgb_out = self.output_projections["rgb"](attended[:, 0])
        nir_out = self.output_projections["nir"](attended[:, 1])
        tir_out = self.output_projections["tir"](attended[:, 2])
        expert_feature = torch.cat([rgb_out, nir_out, tir_out], dim=-1)

        return expert_feature, offsets


class DynamicDeformableMoE(nn.Module):
    """
    Dynamic deformable mixture-of-experts aggregation.

    Input:
        Three tri-modal SplitFeature objects.

    Routing:
        The router uses globally pooled common and specific descriptors
        from all modalities to predict one weight for each expert.

    Experts:
        Each expert performs independent deformable token refinement.

    Output:
        Weighted sum of expert features.

    Important:
        The returned final feature is genuinely calculated from routing
        weights. The routing branch is therefore part of the actual
        forward path and receives gradients from the ReID objective.
    """

    MODALITIES = ("rgb", "nir", "tir")

    def __init__(
        self,
        feature_dim: int,
        num_experts: int = 4,
        modality_output_dim: int = 512,
        router_hidden_dim: int = 512,
        router_temperature: float = 1.0,
        top_k: Optional[int] = None,
        max_offset: float = 2.0,
        expert_dropout: float = 0.0,
        router_dropout: float = 0.0,
        load_balance_weight: float = 0.0,
        router_entropy_weight: float = 0.0,
        share_modality_refiner: bool = False,
    ) -> None:
        super().__init__()

        if feature_dim <= 0:
            raise ValueError(
                f"feature_dim must be positive, got {feature_dim}."
            )

        if num_experts <= 0:
            raise ValueError(
                f"num_experts must be positive, got {num_experts}."
            )

        if router_hidden_dim <= 0:
            raise ValueError(
                "router_hidden_dim must be positive, "
                f"got {router_hidden_dim}."
            )

        if router_temperature <= 0.0:
            raise ValueError(
                "router_temperature must be positive, "
                f"got {router_temperature}."
            )

        if top_k is not None and not 1 <= top_k <= num_experts:
            raise ValueError(
                f"top_k must lie in [1, {num_experts}] or be None, "
                f"got {top_k}."
            )

        if load_balance_weight < 0.0:
            raise ValueError(
                "load_balance_weight must be non-negative."
            )

        if router_entropy_weight < 0.0:
            raise ValueError(
                "router_entropy_weight must be non-negative."
            )

        self.feature_dim = feature_dim
        self.num_experts = num_experts
        self.modality_output_dim = modality_output_dim
        self.output_dim = modality_output_dim * 3
        self.router_temperature = router_temperature
        self.top_k = top_k
        self.load_balance_weight = load_balance_weight
        self.router_entropy_weight = router_entropy_weight

        # For each modality the router receives:
        # pooled common [C] + pooled specific [C].
        router_input_dim = feature_dim * 2 * 3

        self.router = nn.Sequential(
            nn.LayerNorm(router_input_dim),
            nn.Linear(
                router_input_dim,
                router_hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(router_dropout),
            nn.Linear(
                router_hidden_dim,
                num_experts,
            ),
        )

        self.experts = nn.ModuleList([
            DeformableTokenExpert(
                feature_dim=feature_dim,
                modality_output_dim=modality_output_dim,
                max_offset=max_offset,
                dropout=expert_dropout,
                share_modality_refiner=share_modality_refiner,
            )
            for _ in range(num_experts)
        ])

        self.output_norm = nn.LayerNorm(self.output_dim)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """
        Initialize router with random bias to break uniform routing.
        """
        linear_modules = [
            m for m in self.router
            if isinstance(m, nn.Linear)
        ]

        for i, module in enumerate(linear_modules):
            nn.init.xavier_uniform_(module.weight)

            if module.bias is None:
                continue

            is_last = (i == len(linear_modules) - 1)

            if is_last:
                nn.init.uniform_(module.bias, -0.3, 0.3)
            else:
                nn.init.zeros_(module.bias)

    @staticmethod
    def _pool_split(
        split_feature: SplitFeature,
    ) -> Tensor:
        """
        Pool common and specific tokens for routing.

        Returns:
            Tensor [B, 2C].
        """
        common_descriptor = split_feature.common.mean(
            dim=1
        )

        specific_descriptor = split_feature.specific.mean(
            dim=1
        )

        return torch.cat(
            [
                common_descriptor,
                specific_descriptor,
            ],
            dim=-1,
        )

    def _build_router_input(
        self,
        rgb: SplitFeature,
        nir: SplitFeature,
        tir: SplitFeature,
    ) -> Tensor:
        return torch.cat(
            [
                self._pool_split(rgb),
                self._pool_split(nir),
                self._pool_split(tir),
            ],
            dim=-1,
        )

    def _compute_routing_weights(
        self,
        router_input: Tensor,
    ) -> Tensor:
        """
        Compute dense or Top-K sparse routing weights.
        """
        routing_logits = self.router(
            router_input
        )

        routing_logits = (
            routing_logits / self.router_temperature
        )

        dense_weights = torch.softmax(
            routing_logits,
            dim=-1,
        )

        if self.top_k is None or self.top_k == self.num_experts:
            return dense_weights

        top_values, top_indices = torch.topk(
            dense_weights,
            k=self.top_k,
            dim=-1,
        )

        sparse_weights = torch.zeros_like(
            dense_weights
        )

        sparse_weights.scatter_(
            dim=-1,
            index=top_indices,
            src=top_values,
        )

        return sparse_weights / sparse_weights.sum(
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-8)

    def _compute_router_losses(
        self,
        routing_weights: Tensor,
    ) -> Dict[str, Tensor]:
        losses: Dict[str, Tensor] = {}

        mean_expert_usage = routing_weights.mean(
            dim=0
        )

        if self.load_balance_weight > 0.0:
            target_usage = torch.full_like(
                mean_expert_usage,
                1.0 / self.num_experts,
            )

            balance_loss = F.mse_loss(
                mean_expert_usage,
                target_usage,
            )

            losses["moe_load_balance"] = (
                balance_loss * self.load_balance_weight
            )

        if self.router_entropy_weight > 0.0:
            routing_entropy = -(
                routing_weights.clamp_min(1e-8)
                * routing_weights.clamp_min(1e-8).log()
            ).sum(dim=-1).mean()

            # Minimizing negative entropy discourages premature
            # single-expert collapse.
            losses["moe_router_entropy"] = (
                -routing_entropy
                * self.router_entropy_weight
            )

        return losses

    @staticmethod
    def _compute_statistics(
        routing_weights: Tensor,
        expert_offsets: Dict[str, Dict[str, Tensor]],
    ) -> Dict[str, Tensor]:
        statistics: Dict[str, Tensor] = {}

        with torch.no_grad():
            mean_weights = routing_weights.mean(
                dim=0
            )

            for expert_index in range(
                routing_weights.shape[1]
            ):
                statistics[
                    f"expert_{expert_index}_usage"
                ] = mean_weights[
                    expert_index
                ].detach()

            entropy = -(
                routing_weights.clamp_min(1e-8)
                * routing_weights.clamp_min(1e-8).log()
            ).sum(dim=-1).mean()

            statistics["router_entropy"] = entropy.detach()
            statistics["router_max_weight"] = (
                routing_weights.max(dim=-1).values.mean().detach()
            )

            for expert_name, modality_offsets in expert_offsets.items():
                for modality, offsets in modality_offsets.items():
                    statistics[
                        f"{expert_name}_{modality}_offset_abs_mean"
                    ] = offsets.abs().mean().detach()

                    statistics[
                        f"{expert_name}_{modality}_offset_abs_max"
                    ] = offsets.abs().max().detach()

        return statistics

    def forward(
        self,
        rgb: SplitFeature,
        nir: SplitFeature,
        tir: SplitFeature,
        rgb_cls: Tensor,
        nir_cls: Tensor,
        tir_cls: Tensor,
        spatial_size: Tuple[int, int],
    ) -> MoEOutput:
        """
        Args:
            rgb, nir, tir:
                Tri-modal allocation outputs.

            rgb_cls, nir_cls, tir_cls:
                CLS/global features for cross-modal attention [B, D].

            spatial_size:
                Patch-grid height and width.

        Returns:
            MoEOutput with final feature shape:

                [B, 3 * modality_output_dim]

            With modality_output_dim=512:

                [B, 1536]
        """
        router_input = self._build_router_input(
            rgb=rgb,
            nir=nir,
            tir=tir,
        )

        routing_weights = self._compute_routing_weights(
            router_input
        )

        expert_feature_list = []
        expert_offsets: Dict[str, Dict[str, Tensor]] = {}

        for expert_index, expert in enumerate(self.experts):
            expert_feature, offsets = expert(
                rgb=rgb,
                nir=nir,
                tir=tir,
                rgb_cls=rgb_cls,
                nir_cls=nir_cls,
                tir_cls=tir_cls,
                spatial_size=spatial_size,
            )

            expert_feature_list.append(
                expert_feature
            )

            expert_offsets[
                f"expert_{expert_index}"
            ] = offsets

        # [B, K, output_dim]
        expert_features = torch.stack(
            expert_feature_list,
            dim=1,
        )

        # The router weights genuinely determine the final output.
        final_feature = torch.sum(
            expert_features
            * routing_weights.unsqueeze(-1),
            dim=1,
        )

        final_feature = self.output_norm(
            final_feature
        )

        losses = self._compute_router_losses(
            routing_weights=routing_weights
        )

        statistics = self._compute_statistics(
            routing_weights=routing_weights,
            expert_offsets=expert_offsets,
        )

        return MoEOutput(
            feature=final_feature,
            expert_features=expert_features,
            routing_weights=routing_weights,
            losses=losses,
            statistics=statistics,
        )


if __name__ == "__main__":
    from .allocation import ChannelAllocation

    torch.manual_seed(42)

    batch_size = 4
    height = 16
    width = 8
    num_tokens = height * width
    feature_dim = 768

    allocation = ChannelAllocation(
        feature_dim=feature_dim,
        reduction=16,
    )

    moe = DynamicDeformableMoE(
        feature_dim=feature_dim,
        num_experts=4,
        modality_output_dim=512,
        router_hidden_dim=512,
        top_k=None,
        max_offset=2.0,
        load_balance_weight=0.01,
        router_entropy_weight=0.0,
    )

    rgb_tokens = torch.randn(
        batch_size,
        num_tokens,
        feature_dim,
    )

    nir_tokens = torch.randn(
        batch_size,
        num_tokens,
        feature_dim,
    )

    tir_tokens = torch.randn(
        batch_size,
        num_tokens,
        feature_dim,
    )

    rgb_split = allocation(rgb_tokens)
    nir_split = allocation(nir_tokens)
    tir_split = allocation(tir_tokens)

    output = moe(
        rgb=rgb_split,
        nir=nir_split,
        tir=tir_split,
        spatial_size=(height, width),
    )

    assert output.feature.shape == (
        batch_size,
        1536,
    )

    assert output.expert_features.shape == (
        batch_size,
        4,
        1536,
    )

    assert output.routing_weights.shape == (
        batch_size,
        4,
    )

    assert torch.allclose(
        output.routing_weights.sum(dim=-1),
        torch.ones(batch_size),
        atol=1e-5,
    )

    assert torch.isfinite(output.feature).all()

    print("Final feature:", tuple(output.feature.shape))
    print("Expert features:", tuple(output.expert_features.shape))
    print("Routing weights:", tuple(output.routing_weights.shape))

    for name, value in output.statistics.items():
        print(f"{name}: {value.item():.6f}")

    for name, value in output.losses.items():
        print(f"{name}: {value.item():.6f}")

