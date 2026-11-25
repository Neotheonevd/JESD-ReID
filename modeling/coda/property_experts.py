from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import Tensor, nn


@dataclass
class PropertyExpertOutput:
    tokens: Dict[str, Tensor]
    routing_weights: Dict[str, Tensor]
    statistics: Dict[str, Tensor]


class _ResidualPropertyExpert(nn.Module):
    """A lightweight, zero-initialized token expert."""

    def __init__(self, dim: int, bottleneck_dim: int) -> None:
        super().__init__()
        self.adapter = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, dim),
        )
        self.route_norm = nn.LayerNorm(dim)
        self.route_score = nn.Linear(dim, 1)

        # An enabled router must be exactly equivalent to the legacy path
        # before fine-tuning.  Both the residual and its sample-dependent
        # score therefore start at zero.
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        nn.init.zeros_(self.route_score.weight)
        nn.init.zeros_(self.route_score.bias)

    def forward(self, tokens: Tensor, base_logit: Tensor) -> tuple[Tensor, Tensor]:
        descriptor = self.route_norm(tokens).mean(dim=1)
        weight = torch.sigmoid(base_logit + self.route_score(descriptor))
        residual = self.adapter(tokens) * weight.unsqueeze(-1)
        return residual, weight


class PropertyConditionedExpertRouter(nn.Module):
    """Six lightweight common/specific routes with sample-wise gating.

    JESD supplies two properties for each of RGB, NIR and TIR.  A dedicated
    residual expert handles every modality-property pair.  Their corrections
    are injected before the proven three-query deformable fusion module, so
    deformable sampling remains shared within each modality and the legacy
    checkpoint path is preserved exactly at initialization.
    """

    MODALITIES = ("rgb", "nir", "tir")
    PROPERTIES = ("common", "specific")

    def __init__(
        self,
        dim: int,
        bottleneck_dim: int = 64,
        gate_init: float = -2.1972,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if bottleneck_dim <= 0:
            raise ValueError("bottleneck_dim must be positive")
        if residual_scale < 0.0:
            raise ValueError("residual_scale must be non-negative")

        self.residual_scale = float(residual_scale)
        names = [
            f"{modality}_{property_name}"
            for modality in self.MODALITIES
            for property_name in self.PROPERTIES
        ]
        self.experts = nn.ModuleDict(
            {
                name: _ResidualPropertyExpert(dim, bottleneck_dim)
                for name in names
            }
        )
        self.base_logits = nn.ParameterDict(
            {
                name: nn.Parameter(torch.tensor(float(gate_init)))
                for name in names
            }
        )

    def forward(
        self,
        original: Dict[str, Tensor],
        common: Dict[str, Tensor],
        specific: Dict[str, Tensor],
    ) -> PropertyExpertOutput:
        refined: Dict[str, Tensor] = {}
        weights: Dict[str, Tensor] = {}
        statistics: Dict[str, Tensor] = {}

        for modality in self.MODALITIES:
            common_name = f"{modality}_common"
            specific_name = f"{modality}_specific"
            common_delta, common_weight = self.experts[common_name](
                common[modality], self.base_logits[common_name]
            )
            specific_delta, specific_weight = self.experts[specific_name](
                specific[modality], self.base_logits[specific_name]
            )
            refined[modality] = original[modality] + self.residual_scale * (
                common_delta + specific_delta
            )
            weights[common_name] = common_weight
            weights[specific_name] = specific_weight
            statistics[f"{common_name}_weight"] = common_weight.mean().detach()
            statistics[f"{specific_name}_weight"] = specific_weight.mean().detach()
            statistics[f"{common_name}_delta_norm"] = (
                common_delta.norm(dim=-1).mean().detach()
            )
            statistics[f"{specific_name}_delta_norm"] = (
                specific_delta.norm(dim=-1).mean().detach()
            )

        return PropertyExpertOutput(
            tokens=refined,
            routing_weights=weights,
            statistics=statistics,
        )
