from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .allocation import SplitFeature


@dataclass
class HSICOutput:
    """
    Output of the HSIC independence constraint.

    Attributes:
        loss:
            Final weighted HSIC loss used for optimization.

        raw_loss:
            Unweighted mean HSIC value over all modalities.

        modality_losses:
            Individual HSIC values for RGB, NIR and TIR.

        statistics:
            Detached diagnostic values for logging.
    """

    loss: Tensor
    raw_loss: Tensor
    modality_losses: Dict[str, Tensor]
    statistics: Dict[str, Tensor]


class HSICIndependenceLoss(nn.Module):
    """
    Mini-batch normalized HSIC loss.

    This module encourages the common and specific representations
    produced by ChannelAllocation to contain less redundant information.

    For each modality:

        common tokens   [B, N, C]
        specific tokens [B, N, C]

    are first pooled into:

        common descriptor   [B, C]
        specific descriptor [B, C]

    We then construct linear Gram matrices and calculate normalized HSIC:

        HSIC(X, Y) =
            <K_c, L_c>_F
            -------------------------
            ||K_c||_F ||L_c||_F

    where K_c and L_c are centered Gram matrices.

    Minimizing this value reduces statistical dependence between
    common and specific representations.

    The implementation uses float32 internally for numerical stability,
    even when the main training process uses automatic mixed precision.
    """

    MODALITIES = ("rgb", "nir", "tir")

    def __init__(
        self,
        loss_weight: float = 0.1,
        pooling: str = "mean",
        normalize_features: bool = True,
        eps: float = 1e-8,
    ) -> None:
        """
        Args:
            loss_weight:
                Weight applied to the final HSIC loss.

            pooling:
                Method used to convert token features [B, N, C]
                into sample descriptors [B, C].

                Supported values:
                    "mean": mean pooling over all tokens.
                    "max":  max pooling over all tokens.

            normalize_features:
                Whether to L2-normalize pooled descriptors before
                constructing Gram matrices.

            eps:
                Small value used to avoid numerical division by zero.
        """
        super().__init__()

        if loss_weight < 0.0:
            raise ValueError(
                f"loss_weight must be non-negative, got {loss_weight}."
            )

        if pooling not in {"mean", "max"}:
            raise ValueError(
                "pooling must be either 'mean' or 'max', "
                f"but got {pooling!r}."
            )

        if eps <= 0.0:
            raise ValueError(
                f"eps must be positive, got {eps}."
            )

        self.loss_weight = loss_weight
        self.pooling = pooling
        self.normalize_features = normalize_features
        self.eps = eps

    def _pool_tokens(
        self,
        features: Tensor,
        token_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Pool token features into one descriptor per sample.

        Args:
            features:
                Tensor with shape [B, N, C].

            token_mask:
                Optional valid-token mask with shape [B, N].
                Values of 1 denote valid tokens.

        Returns:
            Tensor with shape [B, C].
        """
        if features.ndim != 3:
            raise ValueError(
                "HSIC expects token features with shape [B, N, C], "
                f"but received {tuple(features.shape)}."
            )

        if token_mask is not None:
            if token_mask.ndim != 2:
                raise ValueError(
                    "token_mask must have shape [B, N], "
                    f"but received {tuple(token_mask.shape)}."
                )

            if token_mask.shape != features.shape[:2]:
                raise ValueError(
                    "token_mask shape must match feature batch and token "
                    f"dimensions. Expected {features.shape[:2]}, "
                    f"got {token_mask.shape}."
                )

            mask = token_mask.to(
                device=features.device,
                dtype=features.dtype,
            ).unsqueeze(-1)

            if self.pooling == "mean":
                denominator = mask.sum(dim=1).clamp_min(1.0)
                descriptor = (features * mask).sum(dim=1) / denominator

            else:
                minimum_value = torch.finfo(features.dtype).min

                masked_features = features.masked_fill(
                    mask == 0,
                    minimum_value,
                )

                descriptor = masked_features.max(dim=1).values

                # If one sample contains no valid token, replace its
                # invalid max result with zero.
                invalid_samples = (
                    token_mask.sum(dim=1) == 0
                )

                if invalid_samples.any():
                    descriptor[invalid_samples] = 0.0

        elif self.pooling == "mean":
            descriptor = features.mean(dim=1)

        else:
            descriptor = features.max(dim=1).values

        if self.normalize_features:
            descriptor = F.normalize(
                descriptor,
                p=2,
                dim=-1,
                eps=self.eps,
            )

        return descriptor

    @staticmethod
    def _center_gram(gram: Tensor) -> Tensor:
        """
        Center a batch Gram matrix without explicitly constructing
        the centering matrix H.

        Equivalent to:

            K_centered = H K H

        where:

            H = I - 1/B
        """
        row_mean = gram.mean(dim=1, keepdim=True)
        column_mean = gram.mean(dim=0, keepdim=True)
        total_mean = gram.mean()

        return (
            gram
            - row_mean
            - column_mean
            + total_mean
        )

    def _normalized_linear_hsic(
        self,
        x: Tensor,
        y: Tensor,
    ) -> Tensor:
        """
        Compute normalized linear-kernel HSIC.

        Args:
            x:
                Common descriptors, shape [B, C].

            y:
                Specific descriptors, shape [B, C].

        Returns:
            Scalar normalized dependence value.
        """
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError(
                "HSIC descriptors must have shape [B, C]. "
                f"Received x={tuple(x.shape)}, y={tuple(y.shape)}."
            )

        if x.shape[0] != y.shape[0]:
            raise ValueError(
                "Common and specific descriptors must have the same "
                f"batch size, but got {x.shape[0]} and {y.shape[0]}."
            )

        if x.shape[0] < 2:
            # Preserve the computation graph while returning zero.
            return (x.sum() + y.sum()) * 0.0

        # HSIC is numerically more stable in float32 under AMP.
        x_float = x.float()
        y_float = y.float()

        gram_x = x_float @ x_float.transpose(0, 1)
        gram_y = y_float @ y_float.transpose(0, 1)

        centered_x = self._center_gram(gram_x)
        centered_y = self._center_gram(gram_y)

        numerator = torch.sum(centered_x * centered_y)

        norm_x = torch.linalg.vector_norm(centered_x)
        norm_y = torch.linalg.vector_norm(centered_y)

        denominator = (norm_x * norm_y).clamp_min(self.eps)

        hsic = numerator / denominator

        # Small numerical errors may produce values slightly outside
        # the valid normalized range.
        return hsic.clamp(min=0.0, max=1.0)

    def _single_modality_loss(
        self,
        split_feature: SplitFeature,
        token_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Calculate common-specific dependence for one modality.
        """
        common_descriptor = self._pool_tokens(
            features=split_feature.common,
            token_mask=token_mask,
        )

        specific_descriptor = self._pool_tokens(
            features=split_feature.specific,
            token_mask=token_mask,
        )

        return self._normalized_linear_hsic(
            x=common_descriptor,
            y=specific_descriptor,
        )

    def forward(
        self,
        rgb: SplitFeature,
        nir: SplitFeature,
        tir: SplitFeature,
        token_masks: Optional[Dict[str, Tensor]] = None,
    ) -> HSICOutput:
        """
        Calculate HSIC independence loss over three modalities.

        Args:
            rgb:
                RGB allocation output.

            nir:
                NIR allocation output.

            tir:
                TIR allocation output.

            token_masks:
                Optional dictionary containing valid-token masks:

                    {
                        "rgb": Tensor[B, N],
                        "nir": Tensor[B, N],
                        "tir": Tensor[B, N],
                    }

                This is normally unnecessary when residual token
                selection is used because token count remains unchanged.

        Returns:
            HSICOutput.
        """
        split_features = {
            "rgb": rgb,
            "nir": nir,
            "tir": tir,
        }

        if token_masks is None:
            token_masks = {}

        modality_losses: Dict[str, Tensor] = {}

        for modality in self.MODALITIES:
            modality_losses[modality] = self._single_modality_loss(
                split_feature=split_features[modality],
                token_mask=token_masks.get(modality),
            )

        raw_loss = torch.stack(
            [
                modality_losses["rgb"],
                modality_losses["nir"],
                modality_losses["tir"],
            ]
        ).mean()

        weighted_loss = raw_loss * self.loss_weight

        statistics = {
            "hsic_rgb": modality_losses["rgb"].detach(),
            "hsic_nir": modality_losses["nir"].detach(),
            "hsic_tir": modality_losses["tir"].detach(),
            "hsic_mean": raw_loss.detach(),
            "hsic_weighted": weighted_loss.detach(),
        }

        return HSICOutput(
            loss=weighted_loss,
            raw_loss=raw_loss,
            modality_losses=modality_losses,
            statistics=statistics,
        )


if __name__ == "__main__":
    from .allocation import ChannelAllocation

    torch.manual_seed(42)

    batch_size = 16
    num_tokens = 128
    feature_dim = 768

    allocation = ChannelAllocation(
        feature_dim=feature_dim,
        reduction=16,
        balance_loss_weight=0.01,
    )

    hsic_loss = HSICIndependenceLoss(
        loss_weight=0.1,
        pooling="mean",
        normalize_features=True,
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

    output = hsic_loss(
        rgb=rgb_split,
        nir=nir_split,
        tir=tir_split,
    )

    assert output.loss.ndim == 0
    assert torch.isfinite(output.loss)

    print("Raw HSIC loss:", output.raw_loss.item())
    print("Weighted HSIC loss:", output.loss.item())

    for name, value in output.statistics.items():
        print(f"{name}: {value.item():.6f}")

