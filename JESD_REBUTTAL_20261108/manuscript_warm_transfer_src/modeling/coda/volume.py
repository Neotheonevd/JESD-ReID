from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .allocation import SplitFeature


@dataclass
class VolumeAlignmentOutput:
    """
    Output of common-representation volume alignment.

    Attributes:
        loss:
            Weighted volume alignment loss used for optimization.

        raw_loss:
            Mean unweighted volume over the batch.

        volumes:
            Per-sample geometric volumes, shape [B].

        gram_matrices:
            Per-sample tri-modal Gram matrices, shape [B, 3, 3].

        descriptors:
            Pooled and normalized common descriptors for each modality.

        statistics:
            Detached diagnostic values for logging.
    """

    loss: Tensor
    raw_loss: Tensor
    volumes: Tensor
    gram_matrices: Tensor
    descriptors: Dict[str, Tensor]
    statistics: Dict[str, Tensor]


class CommonVolumeAlignment(nn.Module):
    """
    Tri-modal common-feature alignment through Gram volume minimization.

    Given common representations from RGB, NIR and TIR:

        F_c^rgb, F_c^nir, F_c^tir in R^[B, N, C]

    each token sequence is pooled into one descriptor:

        f_rgb, f_nir, f_tir in R^[B, C]

    The descriptors are L2-normalized and stacked as:

        A = [f_rgb, f_nir, f_tir] in R^[B, C, 3]

    The Gram matrix is:

        G = A^T A in R^[B, 3, 3]

    The geometric volume is:

        volume = sqrt(det(G))

    Minimizing this volume encourages the three modality-common
    representations to become jointly compact without selecting a
    fixed anchor modality.

    The module operates internally in float32 for numerical stability
    under automatic mixed precision.
    """

    MODALITIES = ("rgb", "nir", "tir")

    def __init__(
        self,
        loss_weight: float = 0.1,
        pooling: str = "mean",
        eps: float = 1e-6,
        use_log_volume: bool = False,
        normalize_features: bool = True,
    ) -> None:
        """
        Args:
            loss_weight:
                Weight applied to the final alignment loss.

            pooling:
                Token pooling strategy.

                Supported values:
                    "mean"
                    "max"

            eps:
                Diagonal regularization added to the Gram matrix.

            use_log_volume:
                If False:
                    loss = sqrt(det(G + eps * I))

                If True:
                    loss = 0.5 * logdet(G + eps * I)

                The ordinary volume is closer to the paper formulation.
                The log-volume version may be useful if gradients from
                the determinant are unstable.

            normalize_features:
                Whether to L2-normalize pooled descriptors.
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
        self.eps = eps
        self.use_log_volume = use_log_volume
        self.normalize_features = normalize_features

    def _validate_split_feature(
        self,
        name: str,
        split_feature: SplitFeature,
    ) -> None:
        if not isinstance(split_feature, SplitFeature):
            raise TypeError(
                f"{name} must be SplitFeature, "
                f"but got {type(split_feature)}."
            )

        if split_feature.common.ndim != 3:
            raise ValueError(
                f"{name}.common must have shape [B, N, C], "
                f"but got {tuple(split_feature.common.shape)}."
            )

    def _pool_tokens(
        self,
        features: Tensor,
        token_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Convert token features [B, N, C] into descriptors [B, C].
        """
        if features.ndim != 3:
            raise ValueError(
                "features must have shape [B, N, C], "
                f"but got {tuple(features.shape)}."
            )

        if token_mask is None:
            if self.pooling == "mean":
                descriptor = features.mean(dim=1)
            else:
                descriptor = features.max(dim=1).values

        else:
            if token_mask.ndim != 2:
                raise ValueError(
                    "token_mask must have shape [B, N], "
                    f"but got {tuple(token_mask.shape)}."
                )

            if token_mask.shape != features.shape[:2]:
                raise ValueError(
                    "token_mask must match the batch and token dimensions. "
                    f"Expected {features.shape[:2]}, "
                    f"got {token_mask.shape}."
                )

            mask = token_mask.to(
                device=features.device,
                dtype=features.dtype,
            ).unsqueeze(-1)

            if self.pooling == "mean":
                denominator = mask.sum(dim=1).clamp_min(1.0)

                descriptor = (
                    features * mask
                ).sum(dim=1) / denominator

            else:
                minimum_value = torch.finfo(features.dtype).min

                masked_features = features.masked_fill(
                    mask == 0,
                    minimum_value,
                )

                descriptor = masked_features.max(dim=1).values

                invalid_samples = token_mask.sum(dim=1) == 0

                if invalid_samples.any():
                    descriptor = descriptor.clone()
                    descriptor[invalid_samples] = 0.0

        if self.normalize_features:
            descriptor = F.normalize(
                descriptor,
                p=2,
                dim=-1,
                eps=self.eps,
            )

        return descriptor

    def _build_gram_matrix(
        self,
        rgb_descriptor: Tensor,
        nir_descriptor: Tensor,
        tir_descriptor: Tensor,
    ) -> Tensor:
        """
        Construct one 3x3 Gram matrix for each sample.

        Args:
            rgb_descriptor:
                Shape [B, C].

            nir_descriptor:
                Shape [B, C].

            tir_descriptor:
                Shape [B, C].

        Returns:
            Gram matrices with shape [B, 3, 3].
        """
        if (
            rgb_descriptor.shape != nir_descriptor.shape
            or rgb_descriptor.shape != tir_descriptor.shape
        ):
            raise ValueError(
                "RGB, NIR and TIR descriptors must have identical shapes. "
                f"Received RGB={tuple(rgb_descriptor.shape)}, "
                f"NIR={tuple(nir_descriptor.shape)}, "
                f"TIR={tuple(tir_descriptor.shape)}."
            )

        # [B, C, 3]
        feature_matrix = torch.stack(
            [
                rgb_descriptor,
                nir_descriptor,
                tir_descriptor,
            ],
            dim=-1,
        )

        # [B, 3, 3]
        gram_matrix = torch.bmm(
            feature_matrix.transpose(1, 2),
            feature_matrix,
        )

        return gram_matrix

    def _regularize_gram(
        self,
        gram_matrix: Tensor,
    ) -> Tensor:
        """
        Add eps * I to improve determinant stability.
        """
        identity = torch.eye(
            gram_matrix.shape[-1],
            device=gram_matrix.device,
            dtype=gram_matrix.dtype,
        ).unsqueeze(0)

        return gram_matrix + self.eps * identity

    def _compute_volume(
        self,
        gram_matrix: Tensor,
    ) -> Tensor:
        """
        Compute geometric volume for every sample.

        Returns:
            Tensor with shape [B].
        """
        # torch.linalg.det / slogdet require float32; disable AMP.
        with torch.cuda.amp.autocast(enabled=False):
            regularized_gram = self._regularize_gram(
                gram_matrix.float()
            )

            if self.use_log_volume:
                sign, log_abs_det = torch.linalg.slogdet(
                    regularized_gram
                )

                # Positive semi-definite Gram matrices should have a
                # positive determinant after diagonal regularization.
                valid_log_det = torch.where(
                    sign > 0,
                    log_abs_det,
                    torch.zeros_like(log_abs_det),
                )

                return 0.5 * valid_log_det

            determinant = torch.linalg.det(
                regularized_gram
            )

            # Numerical errors may occasionally produce a tiny negative value.
            determinant = determinant.clamp_min(0.0)

            return torch.sqrt(
                determinant + self.eps
            )
    @staticmethod
    def _pairwise_cosine_statistics(
        gram_matrix: Tensor,
    ) -> Dict[str, Tensor]:
        """
        Since descriptors are normalized, off-diagonal Gram entries
        correspond to pairwise cosine similarities.
        """
        with torch.no_grad():
            rgb_nir = gram_matrix[:, 0, 1].mean()
            rgb_tir = gram_matrix[:, 0, 2].mean()
            nir_tir = gram_matrix[:, 1, 2].mean()

            return {
                "common_cos_rgb_nir": rgb_nir.detach(),
                "common_cos_rgb_tir": rgb_tir.detach(),
                "common_cos_nir_tir": nir_tir.detach(),
                "common_cos_mean": torch.stack(
                    [
                        rgb_nir,
                        rgb_tir,
                        nir_tir,
                    ]
                ).mean().detach(),
            }

    def forward(
        self,
        rgb: SplitFeature,
        nir: SplitFeature,
        tir: SplitFeature,
        token_masks: Optional[Dict[str, Tensor]] = None,
    ) -> VolumeAlignmentOutput:
        """
        Compute tri-modal common volume alignment loss.

        Args:
            rgb:
                RGB allocation output.

            nir:
                NIR allocation output.

            tir:
                TIR allocation output.

            token_masks:
                Optional valid-token masks:

                    {
                        "rgb": Tensor[B, N],
                        "nir": Tensor[B, N],
                        "tir": Tensor[B, N],
                    }

                For residual token selection this should normally be None,
                because suppressed tokens still remain valid features.

        Returns:
            VolumeAlignmentOutput.
        """
        self._validate_split_feature("rgb", rgb)
        self._validate_split_feature("nir", nir)
        self._validate_split_feature("tir", tir)

        if token_masks is None:
            token_masks = {}

        descriptors = {
            "rgb": self._pool_tokens(
                rgb.common,
                token_masks.get("rgb"),
            ),
            "nir": self._pool_tokens(
                nir.common,
                token_masks.get("nir"),
            ),
            "tir": self._pool_tokens(
                tir.common,
                token_masks.get("tir"),
            ),
        }

        # Perform determinant-related calculations in float32.
        gram_matrices = self._build_gram_matrix(
            rgb_descriptor=descriptors["rgb"].float(),
            nir_descriptor=descriptors["nir"].float(),
            tir_descriptor=descriptors["tir"].float(),
        )

        with torch.cuda.amp.autocast(enabled=False):
            volumes = self._compute_volume(
                gram_matrix=gram_matrices,
            )

        raw_loss = volumes.mean()
        weighted_loss = raw_loss * self.loss_weight

        statistics = {
            "volume_mean": volumes.mean().detach(),
            "volume_min": volumes.min().detach(),
            "volume_max": volumes.max().detach(),
            "volume_std": volumes.std(
                unbiased=False
            ).detach(),
            "volume_weighted": weighted_loss.detach(),
        }

        statistics.update(
            self._pairwise_cosine_statistics(
                gram_matrix=gram_matrices,
            )
        )

        return VolumeAlignmentOutput(
            loss=weighted_loss,
            raw_loss=raw_loss,
            volumes=volumes,
            gram_matrices=gram_matrices,
            descriptors=descriptors,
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
    )

    volume_alignment = CommonVolumeAlignment(
        loss_weight=0.1,
        pooling="mean",
        eps=1e-6,
        use_log_volume=False,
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

    output = volume_alignment(
        rgb=rgb_split,
        nir=nir_split,
        tir=tir_split,
    )

    assert output.loss.ndim == 0
    assert output.volumes.shape == (batch_size,)
    assert output.gram_matrices.shape == (
        batch_size,
        3,
        3,
    )
    assert torch.isfinite(output.loss)

    print("Raw volume loss:", output.raw_loss.item())
    print("Weighted volume loss:", output.loss.item())
    print("Gram shape:", tuple(output.gram_matrices.shape))

    for name, value in output.statistics.items():
        print(f"{name}: {value.item():.6f}")