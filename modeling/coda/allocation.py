from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import Tensor, nn


@dataclass
class SplitFeature:
    """
    Output of channel-wise feature allocation.

    Attributes:
        common:
            Common representation with shape [B, N, C].

        specific:
            Modality-specific representation with shape [B, N, C].

        gate:
            Channel allocation weights with shape [B, C].
            Larger values allocate more information to the common branch.

        losses:
            Auxiliary losses produced by the allocation module.

        statistics:
            Detached diagnostic values for logging.
    """

    common: Tensor
    specific: Tensor
    gate: Tensor
    losses: Dict[str, Tensor]
    statistics: Dict[str, Tensor]

    @property
    def reconstructed(self) -> Tensor:
        """
        Reconstruct the original input feature.

        Since:
            common = gate * feature
            specific = (1 - gate) * feature

        we have:
            common + specific = feature
        """
        return self.common + self.specific


class ChannelAllocation(nn.Module):
    """
    Lightweight channel-wise common/specific feature allocation.

    The input token sequence is globally pooled over the token dimension.
    A two-layer MLP predicts one allocation weight for each channel:

        descriptor = MeanPool(F)
        gate       = Sigmoid(MLP(descriptor))

        F_common   = gate * F
        F_specific = (1 - gate) * F

    Input:
        features: Tensor with shape [B, N, C]

    Output:
        SplitFeature
    """

    def __init__(
        self,
        feature_dim: int,
        reduction: int = 16,
        dropout: float = 0.0,
        target_common_ratio: float = 0.5,
        balance_loss_weight: float = 0.0,
        gate_temperature: float = 1.0,
        channel_entropy_weight: float = 0.0,
    ) -> None:
        super().__init__()

        if feature_dim <= 0:
            raise ValueError(
                f"feature_dim must be positive, but got {feature_dim}."
            )

        if reduction <= 0:
            raise ValueError(
                f"reduction must be positive, but got {reduction}."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                f"dropout must be in [0, 1), but got {dropout}."
            )

        if not 0.0 <= target_common_ratio <= 1.0:
            raise ValueError(
                "target_common_ratio must be in [0, 1], "
                f"but got {target_common_ratio}."
            )

        if balance_loss_weight < 0.0:
            raise ValueError(
                "balance_loss_weight must be non-negative, "
                f"but got {balance_loss_weight}."
            )

        if gate_temperature <= 0.0:
            raise ValueError(
                "gate_temperature must be positive, "
                f"but got {gate_temperature}."
            )

        hidden_dim = max(feature_dim // reduction, 16)

        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.target_common_ratio = target_common_ratio
        self.balance_loss_weight = balance_loss_weight
        self.gate_temperature = gate_temperature
        self.channel_entropy_weight = channel_entropy_weight

        # Per-channel learnable bias to allow independent gate values
        # (the MLP bottleneck limits differentiation across channels)
        self.gate_bias = nn.Parameter(torch.zeros(feature_dim))

        self.norm = nn.LayerNorm(feature_dim)

        self.gate_mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, feature_dim),
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """
        Initialize gate MLP with random bias on the last layer
        to break symmetry and let gates differentiate.
        """
        linear_modules = [
            m for m in self.gate_mlp
            if isinstance(m, nn.Linear)
        ]

        for i, module in enumerate(linear_modules):
            nn.init.xavier_uniform_(module.weight)

            if module.bias is None:
                continue

            is_last = (i == len(linear_modules) - 1)

            if is_last:
                nn.init.zeros_(module.weight)
                nn.init.zeros_(module.bias)
            else:
                nn.init.zeros_(module.bias)


    def _validate_input(self, features: Tensor) -> None:
        if not isinstance(features, Tensor):
            raise TypeError(
                f"features must be a torch.Tensor, got {type(features)}."
            )

        if features.ndim != 3:
            raise ValueError(
                "ChannelAllocation expects features with shape [B, N, C], "
                f"but received {tuple(features.shape)}."
            )

        if features.shape[-1] != self.feature_dim:
            raise ValueError(
                "Input channel dimension does not match feature_dim: "
                f"expected {self.feature_dim}, got {features.shape[-1]}."
            )

        if features.shape[0] == 0:
            raise ValueError("Batch dimension cannot be zero.")

        if features.shape[1] == 0:
            raise ValueError("Token dimension cannot be zero.")

    def _compute_gate(
        self,
        features: Tensor,
        token_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute channel-wise allocation weights.

        Args:
            features:
                Token features with shape [B, N, C].

            token_mask:
                Optional valid-token mask with shape [B, N].
                Values should be 1 for valid tokens and 0 for ignored tokens.

        Returns:
            Gate tensor with shape [B, C].
        """
        normalized = self.norm(features)

        if token_mask is None:
            descriptor = normalized.mean(dim=1)

        else:
            if token_mask.ndim != 2:
                raise ValueError(
                    "token_mask must have shape [B, N], "
                    f"but received {tuple(token_mask.shape)}."
                )

            if token_mask.shape != features.shape[:2]:
                raise ValueError(
                    "token_mask shape must match the first two feature "
                    f"dimensions. Expected {features.shape[:2]}, "
                    f"got {token_mask.shape}."
                )

            mask = token_mask.to(
                device=features.device,
                dtype=features.dtype,
            ).unsqueeze(-1)

            denominator = mask.sum(dim=1).clamp_min(1.0)

            descriptor = (normalized * mask).sum(dim=1) / denominator

        gate_logits = self.gate_mlp(descriptor)
        # Per-channel bias allows independent gate values across channels
        gate_logits = gate_logits + self.gate_bias
        gate_logits = gate_logits / self.gate_temperature

        return torch.sigmoid(gate_logits)

    def _compute_entropy_loss(self, gate: Tensor) -> Tensor:
        """Minimize per-channel entropy to push gates toward 0 or 1."""
        eps = 1e-7
        gate_clamped = gate.clamp(eps, 1.0 - eps)
        entropy = -gate_clamped * torch.log(gate_clamped) - \
                  (1.0 - gate_clamped) * torch.log(1.0 - gate_clamped)
        return entropy.mean()

    def _compute_balance_loss(self, gate: Tensor) -> Tensor:
        """
        Prevent the gate from assigning nearly all channels to one branch.

        This is an optional weak regularization term rather than the main
        decoupling objective.
        """
        current_ratio = gate.mean()

        return (
            current_ratio - self.target_common_ratio
        ).pow(2) * self.balance_loss_weight

    @staticmethod
    def _compute_statistics(
        common: Tensor,
        specific: Tensor,
        gate: Tensor,
    ) -> Dict[str, Tensor]:
        """
        Generate detached statistics for TensorBoard or log files.
        """
        with torch.no_grad():
            common_norm = common.norm(
                p=2,
                dim=-1,
            ).mean()

            specific_norm = specific.norm(
                p=2,
                dim=-1,
            ).mean()

            return {
                "gate_mean": gate.mean().detach(),
                "gate_std": gate.std(unbiased=False).detach(),
                "gate_min": gate.min().detach(),
                "gate_max": gate.max().detach(),
                "common_norm": common_norm.detach(),
                "specific_norm": specific_norm.detach(),
            }

    def forward(
        self,
        features: Tensor,
        token_mask: Optional[Tensor] = None,
    ) -> SplitFeature:
        """
        Args:
            features:
                Input feature sequence of shape [B, N, C].

            token_mask:
                Optional token mask of shape [B, N].

        Returns:
            SplitFeature containing common, specific, gate, losses and
            diagnostic statistics.
        """
        self._validate_input(features)

        gate = self._compute_gate(
            features=features,
            token_mask=token_mask,
        )

        expanded_gate = gate.unsqueeze(1)

        common = features * expanded_gate
        specific = features * (1.0 - expanded_gate)

        losses: Dict[str, Tensor] = {}

        if self.balance_loss_weight > 0.0:
            losses["allocation_balance"] = self._compute_balance_loss(gate)

        if self.channel_entropy_weight > 0.0:
            losses["allocation_entropy"] = (
                self._compute_entropy_loss(gate)
                * self.channel_entropy_weight
            )

        statistics = self._compute_statistics(
            common=common,
            specific=specific,
            gate=gate,
        )

        return SplitFeature(
            common=common,
            specific=specific,
            gate=gate,
            losses=losses,
            statistics=statistics,
        )


if __name__ == "__main__":
    torch.manual_seed(42)

    batch_size = 8
    num_tokens = 128
    feature_dim = 768

    module = ChannelAllocation(
        feature_dim=feature_dim,
        reduction=16,
        dropout=0.0,
        target_common_ratio=0.5,
        balance_loss_weight=0.01,
    )

    features = torch.randn(
        batch_size,
        num_tokens,
        feature_dim,
    )

    output = module(features)

    assert output.common.shape == features.shape
    assert output.specific.shape == features.shape
    assert output.gate.shape == (batch_size, feature_dim)

    reconstruction_error = (
        output.reconstructed - features
    ).abs().max()

    assert reconstruction_error < 1e-6, (
        f"Feature reconstruction failed: {reconstruction_error.item()}"
    )

    print("Input shape:", tuple(features.shape))
    print("Common shape:", tuple(output.common.shape))
    print("Specific shape:", tuple(output.specific.shape))
    print("Gate shape:", tuple(output.gate.shape))
    print("Reconstruction error:", reconstruction_error.item())

    for name, value in output.statistics.items():
        print(f"{name}: {value.item():.6f}")

    for name, value in output.losses.items():
        print(f"{name}: {value.item():.6f}")

