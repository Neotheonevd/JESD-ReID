from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .allocation import SplitFeature


@dataclass
class OTAlignmentOutput:
    """
    Output of geometry-aware optimal transport alignment.

    Attributes:
        loss:
            Weighted OT loss used for training.

        raw_loss:
            Mean unweighted OT loss over all modality pairs.

        pair_losses:
            OT loss for RGB-NIR, RGB-TIR and NIR-TIR.

        transport_plans:
            Sinkhorn transport matrices for each modality pair.

        cost_matrices:
            Geometry-aware cross-modal cost matrices.

        statistics:
            Detached diagnostic values for logging.
    """

    loss: Tensor
    raw_loss: Tensor
    pair_losses: Dict[str, Tensor]
    transport_plans: Dict[str, Tensor]
    cost_matrices: Dict[str, Tensor]
    statistics: Dict[str, Tensor]


class SpecificGeometryOT(nn.Module):
    """
    Geometry-aware optimal transport for modality-specific features.

    Standard point-wise alignment would directly minimize distances between
    RGB, NIR and TIR specific features. This may suppress modality-dependent
    information.

    Instead, this module represents every token using its relative distance
    distribution to other tokens inside the same modality. Cross-modal OT is
    then performed between these structural descriptors.

    Pipeline:

        specific tokens [B, N, C]
                |
                v
        intra-modal pairwise distances [B, N, N]
                |
                v
        sorted geometry descriptors [B, N, K]
                |
                v
        cross-modal structural cost [B, N, N]
                |
                v
        Sinkhorn transport plan [B, N, N]
                |
                v
        transport cost

    The use of sorted intra-modal distances makes the descriptor less
    dependent on absolute token ordering.
    """

    PAIRS = (
        ("rgb", "nir"),
        ("rgb", "tir"),
        ("nir", "tir"),
    )

    def __init__(
        self,
        loss_weight: float = 0.1,
        sinkhorn_epsilon: float = 0.05,
        sinkhorn_iterations: int = 20,
        geometry_neighbors: int = 32,
        max_tokens: Optional[int] = 80,
        normalize_features: bool = True,
        detach_transport: bool = False,
        eps: float = 1e-8,
    ) -> None:
        """
        Args:
            loss_weight:
                Weight applied to the final OT loss.

            sinkhorn_epsilon:
                Entropic regularization coefficient.

            sinkhorn_iterations:
                Number of Sinkhorn normalization iterations.

            geometry_neighbors:
                Number of sorted intra-modal distances used as each
                token's structural descriptor.

            max_tokens:
                Maximum token number used by OT. If the input contains more
                tokens, uniformly spaced tokens are selected to control
                memory and computation. Set to None to use all tokens.

            normalize_features:
                Whether to L2-normalize token features before constructing
                pairwise distances.

            detach_transport:
                If True, gradients do not flow through the Sinkhorn transport
                plan, but still flow through the transport cost.

            eps:
                Numerical stability constant.
        """
        super().__init__()

        if loss_weight < 0.0:
            raise ValueError(
                f"loss_weight must be non-negative, got {loss_weight}."
            )

        if sinkhorn_epsilon <= 0.0:
            raise ValueError(
                "sinkhorn_epsilon must be positive, "
                f"got {sinkhorn_epsilon}."
            )

        if sinkhorn_iterations <= 0:
            raise ValueError(
                "sinkhorn_iterations must be positive, "
                f"got {sinkhorn_iterations}."
            )

        if geometry_neighbors <= 0:
            raise ValueError(
                "geometry_neighbors must be positive, "
                f"got {geometry_neighbors}."
            )

        if max_tokens is not None and max_tokens <= 1:
            raise ValueError(
                "max_tokens must be greater than 1 or None, "
                f"got {max_tokens}."
            )

        if eps <= 0.0:
            raise ValueError(
                f"eps must be positive, got {eps}."
            )

        self.loss_weight = loss_weight
        self.sinkhorn_epsilon = sinkhorn_epsilon
        self.sinkhorn_iterations = sinkhorn_iterations
        self.geometry_neighbors = geometry_neighbors
        self.max_tokens = max_tokens
        self.normalize_features = normalize_features
        self.detach_transport = detach_transport
        self.eps = eps

    @staticmethod
    def _validate_specific(
        name: str,
        split_feature: SplitFeature,
    ) -> None:
        if not isinstance(split_feature, SplitFeature):
            raise TypeError(
                f"{name} must be SplitFeature, got {type(split_feature)}."
            )

        if split_feature.specific.ndim != 3:
            raise ValueError(
                f"{name}.specific must have shape [B, N, C], "
                f"but got {tuple(split_feature.specific.shape)}."
            )

    def _reduce_tokens(self, features: Tensor) -> Tensor:
        """
        Uniformly reduce token count when necessary.

        Args:
            features:
                Tensor of shape [B, N, C].

        Returns:
            Tensor of shape [B, N_reduced, C].
        """
        num_tokens = features.shape[1]

        if self.max_tokens is None or num_tokens <= self.max_tokens:
            return features

        indices = torch.linspace(
            0,
            num_tokens - 1,
            steps=self.max_tokens,
            device=features.device,
        ).round().long()

        return features.index_select(
            dim=1,
            index=indices,
        )

    def _prepare_tokens(self, features: Tensor) -> Tensor:
        """
        Prepare tokens for geometry computation.
        """
        features = self._reduce_tokens(features)

        if self.normalize_features:
            features = F.normalize(
                features,
                p=2,
                dim=-1,
                eps=self.eps,
            )

        return features.float()

    def _pairwise_distances(self, features: Tensor) -> Tensor:
        """
        Compute intra-modal Euclidean distance matrices.

        Args:
            features:
                Shape [B, N, C].

        Returns:
            Pairwise distances with shape [B, N, N].
        """
        distances = torch.cdist(
            features,
            features,
            p=2,
        )

        return distances

    def _geometry_descriptors(
        self,
        features: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """
        Build a structural descriptor for every token.

        Each descriptor contains the nearest sorted distances from that token
        to other tokens in the same modality.

        Args:
            features:
                Shape [B, N, C].

        Returns:
            descriptors:
                Shape [B, N, K].

            distance_matrix:
                Shape [B, N, N].
        """
        distance_matrix = self._pairwise_distances(features)

        num_tokens = distance_matrix.shape[-1]

        # Exclude the zero self-distance.
        neighbor_count = min(
            self.geometry_neighbors,
            max(num_tokens - 1, 1),
        )

        sorted_distances = torch.sort(
            distance_matrix,
            dim=-1,
        ).values

        descriptors = sorted_distances[
            ...,
            1:neighbor_count + 1,
        ]

        descriptor_scale = descriptors.mean(
            dim=-1,
            keepdim=True,
        ).clamp_min(self.eps)

        descriptors = descriptors / descriptor_scale

        return descriptors, distance_matrix

    @staticmethod
    def _structural_cost(
        descriptor_a: Tensor,
        descriptor_b: Tensor,
    ) -> Tensor:
        """
        Compute cross-modal cost between geometry descriptors.

        Args:
            descriptor_a:
                Shape [B, N_a, K].

            descriptor_b:
                Shape [B, N_b, K].

        Returns:
            Cost matrix [B, N_a, N_b].
        """
        return torch.cdist(
            descriptor_a,
            descriptor_b,
            p=2,
        ).pow(2)

    def _sinkhorn(
        self,
        cost: Tensor,
    ) -> Tensor:
        """
        Compute an entropy-regularized transport plan using log-domain
        Sinkhorn iterations.

        Uniform source and target marginals are used.

        Args:
            cost:
                Shape [B, N, M].

        Returns:
            Transport plan with shape [B, N, M].
        """
        batch_size, num_source, num_target = cost.shape

        log_source = torch.full(
            (batch_size, num_source),
            fill_value=-torch.log(
                torch.tensor(
                    float(num_source),
                    device=cost.device,
                    dtype=cost.dtype,
                )
            ),
            device=cost.device,
            dtype=cost.dtype,
        )

        log_target = torch.full(
            (batch_size, num_target),
            fill_value=-torch.log(
                torch.tensor(
                    float(num_target),
                    device=cost.device,
                    dtype=cost.dtype,
                )
            ),
            device=cost.device,
            dtype=cost.dtype,
        )

        log_kernel = -cost / self.sinkhorn_epsilon

        log_u = torch.zeros_like(log_source)
        log_v = torch.zeros_like(log_target)

        for _ in range(self.sinkhorn_iterations):
            log_u = log_source - torch.logsumexp(
                log_kernel + log_v.unsqueeze(1),
                dim=2,
            )

            log_v = log_target - torch.logsumexp(
                log_kernel + log_u.unsqueeze(2),
                dim=1,
            )

        log_transport = (
            log_kernel
            + log_u.unsqueeze(2)
            + log_v.unsqueeze(1)
        )

        transport = torch.exp(log_transport)

        transport = transport / transport.sum(
            dim=(1, 2),
            keepdim=True,
        ).clamp_min(self.eps)

        return transport

    def _pair_ot(
        self,
        feature_a: Tensor,
        feature_b: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Compute geometry-aware OT loss for one modality pair.

        Returns:
            loss:
                Scalar transport loss.

            transport:
                Shape [B, N, M].

            cost:
                Shape [B, N, M].
        """
        valid_a = feature_a.abs().sum(dim=-1).ne(0)
        valid_b = feature_b.abs().sum(dim=-1).ne(0)
        if not bool(valid_a.all() and valid_b.all()):
            from .masked_relational_ot import masked_pair_ot
            return masked_pair_ot(self, feature_a, feature_b)

        prepared_a = self._prepare_tokens(feature_a)
        prepared_b = self._prepare_tokens(feature_b)

        descriptor_a, _ = self._geometry_descriptors(prepared_a)
        descriptor_b, _ = self._geometry_descriptors(prepared_b)

        common_neighbors = min(
            descriptor_a.shape[-1],
            descriptor_b.shape[-1],
        )

        descriptor_a = descriptor_a[..., :common_neighbors]
        descriptor_b = descriptor_b[..., :common_neighbors]

        cost = self._structural_cost(
            descriptor_a=descriptor_a,
            descriptor_b=descriptor_b,
        )

        transport = self._sinkhorn(cost)

        if self.detach_transport:
            transport_for_loss = transport.detach()
        else:
            transport_for_loss = transport

        per_sample_loss = (
            transport_for_loss * cost
        ).sum(dim=(1, 2))

        loss = per_sample_loss.mean()

        return loss, transport, cost

    def forward(
        self,
        rgb: SplitFeature,
        nir: SplitFeature,
        tir: SplitFeature,
    ) -> OTAlignmentOutput:
        """
        Align specific-feature geometry across three modality pairs.

        Args:
            rgb:
                RGB SplitFeature.

            nir:
                NIR SplitFeature.

            tir:
                TIR SplitFeature.

        Returns:
            OTAlignmentOutput.
        """
        self._validate_specific("rgb", rgb)
        self._validate_specific("nir", nir)
        self._validate_specific("tir", tir)

        features = {
            "rgb": rgb.specific,
            "nir": nir.specific,
            "tir": tir.specific,
        }

        pair_losses: Dict[str, Tensor] = {}
        transport_plans: Dict[str, Tensor] = {}
        cost_matrices: Dict[str, Tensor] = {}

        for modality_a, modality_b in self.PAIRS:
            pair_name = f"{modality_a}_{modality_b}"

            pair_loss, transport, cost = self._pair_ot(
                feature_a=features[modality_a],
                feature_b=features[modality_b],
            )

            pair_losses[pair_name] = pair_loss
            transport_plans[pair_name] = transport
            cost_matrices[pair_name] = cost

        raw_loss = torch.stack(
            list(pair_losses.values())
        ).mean()

        weighted_loss = raw_loss * self.loss_weight

        statistics: Dict[str, Tensor] = {
            "ot_mean": raw_loss.detach(),
            "ot_weighted": weighted_loss.detach(),
        }

        for pair_name, pair_loss in pair_losses.items():
            statistics[f"ot_{pair_name}"] = pair_loss.detach()

            plan = transport_plans[pair_name]
            cost = cost_matrices[pair_name]

            with torch.no_grad():
                plan_entropy = -(
                    plan.clamp_min(self.eps)
                    * plan.clamp_min(self.eps).log()
                ).sum(dim=(1, 2)).mean()

                statistics[
                    f"ot_{pair_name}_plan_entropy"
                ] = plan_entropy.detach()

                statistics[
                    f"ot_{pair_name}_cost_mean"
                ] = cost.mean().detach()

        return OTAlignmentOutput(
            loss=weighted_loss,
            raw_loss=raw_loss,
            pair_losses=pair_losses,
            transport_plans=transport_plans,
            cost_matrices=cost_matrices,
            statistics=statistics,
        )


if __name__ == "__main__":
    from .allocation import ChannelAllocation

    torch.manual_seed(42)

    batch_size = 8
    num_tokens = 128
    feature_dim = 768

    allocation = ChannelAllocation(
        feature_dim=feature_dim,
        reduction=16,
    )

    geometry_ot = SpecificGeometryOT(
        loss_weight=0.1,
        sinkhorn_epsilon=0.05,
        sinkhorn_iterations=20,
        geometry_neighbors=32,
        max_tokens=80,
        normalize_features=True,
        detach_transport=False,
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

    output = geometry_ot(
        rgb=rgb_split,
        nir=nir_split,
        tir=tir_split,
    )

    assert output.loss.ndim == 0
    assert torch.isfinite(output.loss)
    assert len(output.pair_losses) == 3

    print("Raw OT loss:", output.raw_loss.item())
    print("Weighted OT loss:", output.loss.item())

    for name, value in output.statistics.items():
        print(f"{name}: {value.item():.6f}")
