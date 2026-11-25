from __future__ import annotations

from .viz import get_viz_collector

from dataclasses import dataclass
import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .token_selection import (
    CrossModalDeformableFusion,
    ModalInteractive,
    SoftTokenModulation,
    TokenSelection,
)
from .common_funnel import CommonSubspaceFunnel
from .jesd import JointlyExplainableSemanticDecomposition
from .allocation import SplitFeature
from .ot import SpecificGeometryOT
from .property_experts import PropertyConditionedExpertRouter


@dataclass
class CODAOutput:
    """
    CODAHead output for Stage 2.
    """
    feature: Tensor
    visual_feature: Tensor
    losses: Dict[str, Tensor]
    statistics: Dict[str, Tensor]
    selected: "TokenSelectionOutput"
    common_descriptor: Optional[Tensor] = None


class CODAHead(nn.Module):
    """
    Stage 2 CODA head.

    Pipeline:
        tri-modal tokens
            ↓
        TokenSelection (Signal-paper, topk=80)
            ↓
        Identity Split (all common, specific=0)
            ↓
        CrossModalDeformableFusion (3 independent deformable aggregations)
            ↓
        ModalInteractive (cross-modal fusion)
            ↓
        [B, 1536] feature
    """

    MODALITIES = ("rgb", "nir", "tir")

    def __init__(
        self,
        cfg,
        token_dim: int = 512,
        global_dim: int = 512,
    ) -> None:
        super().__init__()

        self.cfg = cfg
        self.token_dim = token_dim
        self.global_dim = global_dim

        # Spatial size
        image_height = int(cfg.INPUT.SIZE_TRAIN[0])
        image_width = int(cfg.INPUT.SIZE_TRAIN[1])
        stride_height = int(cfg.MODEL.STRIDE_SIZE[0])
        stride_width = int(cfg.MODEL.STRIDE_SIZE[1])

        self.spatial_size = (
            image_height // stride_height,
            image_width // stride_width,
        )
        self.expected_num_tokens = self.spatial_size[0] * self.spatial_size[1]

        # Stage 2: TokenSelection → CrossModalDeformableFusion → ModalInteractive
        self.stage2_token_selector = TokenSelection(
            dim=token_dim,
            k=int(getattr(cfg.CODA, "STAGE2_TOPK", 80)),
        )
        self.deformable_fusion = CrossModalDeformableFusion(
            dim=token_dim,
            output_dim=int(cfg.CODA.EXPERT_DIM),
            max_offset=float(cfg.CODA.MAX_OFFSET),
            keep_tokens=True,
        )
        self.stage2_modal_interactive = ModalInteractive(
            dim=token_dim,
            num_heads=8,
        )
        # Single-stage residual protection for the visual-token interaction.
        # The zero-token path reproduces the strong global-query baseline,
        # while the full JESD/expert path learns an additive visual delta.
        # A small non-zero initialization keeps every module trainable from
        # the first step without allowing noisy local evidence to overwrite
        # the global representation early in optimization.
        visual_gate_init = float(
            os.environ.get(
                "RGBNT_VISUAL_INTERACTION_GATE_INIT",
                str(getattr(cfg.CODA, "VISUAL_INTERACTION_GATE_INIT", 0.05)),
            )
        )
        if not 0.0 < visual_gate_init < 1.0:
            raise ValueError(
                "RGBNT_VISUAL_INTERACTION_GATE_INIT must be in (0, 1), "
                f"got {visual_gate_init}."
            )
        self.visual_interaction_gate_logit = nn.Parameter(
            torch.logit(torch.tensor(visual_gate_init))
        )

        # Global descriptor → CLS token
        self.global_to_token = nn.Sequential(
            nn.LayerNorm(global_dim),
            nn.Linear(global_dim, token_dim),
        )

        self.output_dim = 3 * token_dim

        self._init_weights()

        # Optional modules are created only after every Stage 2 parameter.
        # This preserves the exact Stage 2 RNG/initialization trajectory.
        self.common_funnel_enabled = bool(
            getattr(cfg.CODA, "COMMON_FUNNEL_ENABLED", False)
        )
        self.jesd_enabled = bool(getattr(cfg.CODA, "JESD_ENABLED", False))
        self.soft_denoise_enabled = bool(
            getattr(cfg.CODA, "SOFT_DENOISE_ENABLED", False)
        )
        self.deformable_experts_enabled = bool(
            getattr(cfg.CODA, "DEFORMABLE_EXPERTS_ENABLED", True)
        )
        self.common_dme_enabled = bool(
            getattr(cfg.CODA, "COMMON_DME_ENABLED", False)
        )
        self.common_dme_test_gate = float(
            getattr(cfg.CODA, "COMMON_DME_TEST_GATE", -1.0)
        )
        self.property_experts_enabled = bool(
            getattr(cfg.CODA, "PROPERTY_EXPERTS_ENABLED", False)
        )
        self.common_funnel = None
        self.common_to_feature = None
        self.common_residual_gate = None
        self.common_dme_gate = None
        self.property_expert_router = None
        if self.common_funnel_enabled:
            common_funnel_class = (
                JointlyExplainableSemanticDecomposition
                if self.jesd_enabled
                else CommonSubspaceFunnel
            )
            common_funnel_kwargs = dict(
                dim=token_dim,
                num_slots=int(getattr(cfg.CODA, "COMMON_NUM_SLOTS", 1)),
                num_heads=int(getattr(cfg.CODA, "COMMON_NUM_HEADS", 8)),
                compact_weight=float(
                    getattr(cfg.CODA, "COMMON_COMPACT_WEIGHT", 0.0)
                ),
                capacity_weight=float(
                    getattr(cfg.CODA, "COMMON_CAPACITY_WEIGHT", 0.0)
                ),
                gram_weight=float(
                    getattr(cfg.CODA, "COMMON_GRAM_WEIGHT", 0.0)
                ),
                volume_weight=float(
                    getattr(cfg.CODA, "COMMON_VOLUME_WEIGHT", 0.0)
                ),
                volume_eps=float(
                    getattr(cfg.CODA, "COMMON_VOLUME_EPS", 1e-4)
                ),
                variance_target=float(
                    getattr(cfg.CODA, "COMMON_VARIANCE_TARGET", 1.0)
                ),
            )
            if self.jesd_enabled:
                common_funnel_kwargs.update(
                    latent_dim=int(getattr(cfg.CODA, "JESD_LATENT_DIM", 64)),
                    adapter_rank=int(
                        getattr(cfg.CODA, "JESD_ADAPTER_RANK", 8)
                    ),
                    ridge=float(getattr(cfg.CODA, "JESD_RIDGE", 1e-2)),
                )
            self.common_funnel = common_funnel_class(**common_funnel_kwargs)
            self.common_to_feature = nn.Linear(
                token_dim, 3 * token_dim
            )
            nn.init.zeros_(self.common_to_feature.weight)
            nn.init.zeros_(self.common_to_feature.bias)
            with torch.no_grad():
                identity = torch.eye(token_dim)
                for block_index in range(3):
                    start = block_index * token_dim
                    self.common_to_feature.weight[
                        start:start + token_dim
                    ].copy_(identity)
            self.common_residual_gate = nn.Parameter(
                torch.tensor(
                    float(
                        getattr(
                            cfg.CODA,
                            "COMMON_RESIDUAL_INIT",
                            -2.9444,
                        )
                    )
                )
            )
            if self.common_dme_enabled:
                self.common_dme_gate = nn.Parameter(
                    torch.tensor(
                        float(
                            getattr(
                                cfg.CODA, "COMMON_DME_INIT", -4.5951
                            )
                        )
                    )
                )
            if self.property_experts_enabled:
                self.property_expert_router = PropertyConditionedExpertRouter(
                    dim=token_dim,
                    bottleneck_dim=int(
                        getattr(cfg.CODA, "PROPERTY_EXPERT_BOTTLENECK", 64)
                    ),
                    gate_init=float(
                        getattr(cfg.CODA, "PROPERTY_EXPERT_GATE_INIT", -2.1972)
                    ),
                    residual_scale=float(
                        getattr(cfg.CODA, "PROPERTY_EXPERT_SCALE", 1.0)
                    ),
                )
        # Create the new denoising module after the frozen 56.6 Common
        # branch so adding D1 does not alter Common's RNG initialization.
        self.soft_token_modulation = None
        if self.soft_denoise_enabled:
            # Optional ablations must not perturb the downstream BN/classifier
            # initialization that produced the 56.6 reference trajectory.
            cpu_rng_state = torch.get_rng_state()
            self.soft_token_modulation = SoftTokenModulation(
                dim=token_dim,
                temperature=float(
                    getattr(cfg.CODA, "SOFT_DENOISE_TEMPERATURE", 0.5)
                ),
                enhance_init=float(
                    getattr(cfg.CODA, "SOFT_DENOISE_ENHANCE_INIT", 0.10)
                ),
                suppress_init=float(
                    getattr(cfg.CODA, "SOFT_DENOISE_SUPPRESS_INIT", 0.10)
                ),
                min_weight=float(
                    getattr(cfg.CODA, "SOFT_DENOISE_MIN_WEIGHT", 0.20)
                ),
            )
            torch.set_rng_state(cpu_rng_state)
        self.specific_ot = None
        ot_weight = float(getattr(cfg.CODA, "SPECIFIC_OT_WEIGHT", 0.0))
        if ot_weight > 0.0:
            max_tokens = int(getattr(cfg.CODA, "OT_MAX_TOKENS", 80))
            self.specific_ot = SpecificGeometryOT(
                loss_weight=ot_weight,
                sinkhorn_epsilon=float(cfg.CODA.OT_EPSILON),
                sinkhorn_iterations=int(cfg.CODA.OT_ITERATIONS),
                geometry_neighbors=int(cfg.CODA.OT_NEIGHBORS),
                max_tokens=max_tokens if max_tokens > 0 else None,
                detach_transport=bool(cfg.CODA.OT_DETACH_PLAN),
            )
        self.aux_warmup_epochs = int(
            getattr(cfg.CODA, "AUX_WARMUP_EPOCHS", 5)
        )

    def _init_weights(self) -> None:
        projector = self.global_to_token[-1]
        if isinstance(projector, nn.Linear):
            nn.init.xavier_uniform_(projector.weight)
            if projector.bias is not None:
                nn.init.zeros_(projector.bias)

    # =============================================================
    # Validation
    # =============================================================

    def _validate_tokens(self, name: str, tokens: Tensor) -> None:
        if tokens.ndim != 3:
            raise ValueError(f"{name}_tokens shape: {tuple(tokens.shape)}")
        if tokens.shape[-1] != self.token_dim:
            raise ValueError(f"{name}_tokens channel: {tokens.shape[-1]} != {self.token_dim}")
        if tokens.shape[1] != self.expected_num_tokens:
            raise ValueError(f"{name}_tokens num: {tokens.shape[1]} != {self.expected_num_tokens}")

    def _validate_global(self, name: str, global_feature: Tensor) -> None:
        if global_feature.ndim != 2:
            raise ValueError(f"{name}_global shape: {tuple(global_feature.shape)}")
        if global_feature.shape[-1] != self.global_dim:
            raise ValueError(f"{name}_global dim: {global_feature.shape[-1]} != {self.global_dim}")

    def _validate_inputs(
        self,
        rgb_tokens: Tensor, nir_tokens: Tensor, tir_tokens: Tensor,
        rgb_global: Tensor, nir_global: Tensor, tir_global: Tensor,
    ) -> None:
        self._validate_tokens("rgb", rgb_tokens)
        self._validate_tokens("nir", nir_tokens)
        self._validate_tokens("tir", tir_tokens)
        self._validate_global("rgb", rgb_global)
        self._validate_global("nir", nir_global)
        self._validate_global("tir", tir_global)

        batch_size = rgb_tokens.shape[0]
        for name, feat in [("nir", nir_tokens), ("tir", tir_tokens)]:
            if feat.shape[0] != batch_size:
                raise ValueError(f"{name} batch size mismatch")

    # =============================================================
    # Forward
    # =============================================================

    def forward(
        self,
        rgb_tokens: Tensor,
        nir_tokens: Tensor,
        tir_tokens: Tensor,
        rgb_global: Tensor,
        nir_global: Tensor,
        tir_global: Tensor,
        rgb_text_global: Optional[Tensor] = None,
        nir_text_global: Optional[Tensor] = None,
        tir_text_global: Optional[Tensor] = None,
        epoch: Optional[int] = None,
    ) -> CODAOutput:
        self._validate_inputs(
            rgb_tokens=rgb_tokens,
            nir_tokens=nir_tokens,
            tir_tokens=tir_tokens,
            rgb_global=rgb_global,
            nir_global=nir_global,
            tir_global=tir_global,
        )

        losses: Dict[str, Tensor] = {}
        statistics: Dict[str, Tensor] = {}

        # Step 1: global → CLS token
        rgb_cls = self.global_to_token(rgb_global)
        nir_cls = self.global_to_token(nir_global)
        tir_cls = self.global_to_token(tir_global)

        # Step 2: retain the strong top-k path; soft modulation optionally
        # reweights its output instead of replacing its inductive bias.
        rgb_hard, nir_hard, tir_hard = self.stage2_token_selector(
            rgb_tokens, nir_tokens, tir_tokens,
            rgb_cls, nir_cls, tir_cls,
        )
        if self.soft_denoise_enabled:
            if any(
                value is None
                for value in (
                    rgb_text_global,
                    nir_text_global,
                    tir_text_global,
                )
            ):
                raise ValueError(
                    "SOFT_DENOISE_ENABLED requires three text-global features."
                )
            soft_output = self.soft_token_modulation(
                rgb_tokens=rgb_hard,
                nir_tokens=nir_hard,
                tir_tokens=tir_hard,
                rgb_global=rgb_cls,
                nir_global=nir_cls,
                tir_global=tir_cls,
                rgb_text_global=rgb_text_global,
                nir_text_global=nir_text_global,
                tir_text_global=tir_text_global,
            )
            rgb_sel = soft_output.rgb
            nir_sel = soft_output.nir
            tir_sel = soft_output.tir
            statistics.update(
                {
                    f"soft_denoise/{key}": value
                    for key, value in soft_output.statistics.items()
                }
            )
        else:
            rgb_sel, nir_sel, tir_sel = rgb_hard, nir_hard, tir_hard

        # Step 3: optional text-conditioned common-subspace funnel.
        common_output = None
        if self.common_funnel_enabled:
            if any(
                value is None
                for value in (
                    rgb_text_global,
                    nir_text_global,
                    tir_text_global,
                )
            ):
                raise ValueError(
                    "COMMON_FUNNEL_ENABLED requires three real "
                    "text-global features."
                )
            common_output = self.common_funnel(
                rgb_tokens=rgb_sel,
                nir_tokens=nir_sel,
                tir_tokens=tir_sel,
                rgb_text_global=rgb_text_global,
                nir_text_global=nir_text_global,
                tir_text_global=tir_text_global,
            )
            warmup = min(
                1.0,
                max(0.0, float(epoch or 0) / max(1, self.aux_warmup_epochs)),
            )
            for key in ("common_gram", "common_volume"):
                if key in common_output.losses:
                    common_output.losses[key] = (
                        common_output.losses[key] * warmup
                    )
            losses.update(common_output.losses)
            statistics.update(
                {
                    f"common_funnel/{key}": value
                    for key, value in common_output.statistics.items()
                }
            )
            if self.specific_ot is not None:
                empty = common_output.common_descriptor.new_zeros(())
                def wrap(name):
                    specific = common_output.specific_residual[name]
                    return SplitFeature(
                        common=torch.zeros_like(specific),
                        specific=specific,
                        gate=torch.zeros_like(specific[:, 0]),
                        losses={},
                        statistics={},
                    )
                ot_output = self.specific_ot(
                    wrap("rgb"), wrap("nir"), wrap("tir")
                )
                losses["specific_ot"] = ot_output.loss * warmup
                statistics.update(
                    {
                        f"specific_ot/{key}": value
                        for key, value in ot_output.statistics.items()
                    }
                )
                statistics["specific_ot/warmup"] = empty.new_tensor(warmup)

        # Step 4: keep three Common routes and feed them to DME. The
        # near-zero gate preserves the proven Stage-3 path at initialization.
        dme_rgb, dme_nir, dme_tir = rgb_sel, nir_sel, tir_sel
        if common_output is not None and self.property_expert_router is not None:
            property_output = self.property_expert_router(
                original={"rgb": rgb_sel, "nir": nir_sel, "tir": tir_sel},
                common=common_output.common_reconstruction,
                specific=common_output.specific_residual,
            )
            dme_rgb = property_output.tokens["rgb"]
            dme_nir = property_output.tokens["nir"]
            dme_tir = property_output.tokens["tir"]
            statistics.update(
                {
                    f"property_experts/{key}": value
                    for key, value in property_output.statistics.items()
                }
            )
        if common_output is not None and self.common_dme_enabled:
            if not self.training and self.common_dme_test_gate >= 0.0:
                common_dme_gate = self.common_dme_gate.new_tensor(
                    self.common_dme_test_gate
                )
            else:
                common_dme_gate = torch.sigmoid(self.common_dme_gate)
            dme_rgb = (
                (1.0 - common_dme_gate) * dme_rgb
                + common_dme_gate
                * common_output.common_reconstruction["rgb"]
            )
            dme_nir = (
                (1.0 - common_dme_gate) * dme_nir
                + common_dme_gate
                * common_output.common_reconstruction["nir"]
            )
            dme_tir = (
                (1.0 - common_dme_gate) * dme_tir
                + common_dme_gate
                * common_output.common_reconstruction["tir"]
            )
            statistics["common_funnel/dme_gate"] = (
                common_dme_gate.detach()
            )

        if self.deformable_experts_enabled:
            rgb_refined, nir_refined, tir_refined = self.deformable_fusion(
                dme_rgb, dme_nir, dme_tir,
                spatial_size=self.spatial_size,
            )
        else:
            rgb_refined, nir_refined, tir_refined = (
                dme_rgb, dme_nir, dme_tir
            )

        # Step 5: ModalInteractive.  JESD's semantic observations are compact,
        # but its reconstructions retain the original spatial token count.  For
        # the optional compact path, expose the semantic slots directly and add
        # only the most CLS-relevant specific residual tokens.  The selected
        # indices gather the corresponding refined tokens so the preceding DME
        # path remains useful without flooding the final attention with every
        # spatial location.
        compact_specific_topk = int(
            os.environ.get(
                "RGBNT_COMPACT_FUSION_SPECIFIC_TOPK",
                str(getattr(self.cfg.CODA, "COMPACT_FUSION_SPECIFIC_TOPK", 0)),
            )
        )
        fusion_rgb, fusion_nir, fusion_tir = (
            rgb_refined, nir_refined, tir_refined
        )
        if compact_specific_topk > 0:
            if common_output is None:
                raise RuntimeError(
                    "Compact fusion requires COMMON_FUNNEL_ENABLED."
                )
            batch, total_slots, dim = common_output.common_slots.shape
            modal_slot_count = total_slots // 3
            modal_slots = common_output.common_slots.reshape(
                batch, 3, modal_slot_count, dim
            )

            def compact_tokens(name, index, refined, cls_token):
                specific = common_output.specific_residual[name]
                count = min(compact_specific_topk, specific.shape[1])
                scores = torch.einsum(
                    "bnd,bd->bn",
                    F.normalize(specific, p=2, dim=-1),
                    F.normalize(cls_token, p=2, dim=-1),
                ).abs()
                indices = scores.topk(count, dim=1).indices
                selected = refined.gather(
                    1, indices.unsqueeze(-1).expand(-1, -1, refined.shape[-1])
                )
                return torch.cat((modal_slots[:, index], selected), dim=1)

            fusion_rgb = compact_tokens("rgb", 0, rgb_refined, rgb_cls)
            fusion_nir = compact_tokens("nir", 1, nir_refined, nir_cls)
            fusion_tir = compact_tokens("tir", 2, tir_refined, tir_cls)
            statistics["compact_fusion/specific_topk"] = (
                rgb_refined.new_tensor(compact_specific_topk)
            )

        visual_feature = self.stage2_modal_interactive(
            fusion_rgb, fusion_nir, fusion_tir,
            rgb_cls, nir_cls, tir_cls,
        )
        global_feature = self.stage2_modal_interactive(
            torch.zeros_like(rgb_refined),
            torch.zeros_like(nir_refined),
            torch.zeros_like(tir_refined),
            rgb_cls, nir_cls, tir_cls,
        )
        visual_interaction_gate = torch.sigmoid(
            self.visual_interaction_gate_logit
        )
        final_feature = global_feature + visual_interaction_gate * (
            visual_feature - global_feature
        )
        statistics["visual_interaction/gate"] = (
            visual_interaction_gate.detach()
        )
        if common_output is not None:
            common_delta = self.common_to_feature(
                common_output.common_descriptor
            )
            residual_gate = torch.sigmoid(
                self.common_residual_gate
            )
            final_feature = (
                final_feature + residual_gate * common_delta
            )
            statistics["common_funnel/residual_gate"] = (
                residual_gate.detach()
            )

        if final_feature.ndim != 2:
            raise RuntimeError(f"Final feature must be [B, D], got {tuple(final_feature.shape)}")
        if final_feature.shape[-1] != self.output_dim:
            raise RuntimeError(f"Output dim {final_feature.shape[-1]} != {self.output_dim}")

        return CODAOutput(
            feature=final_feature,
            visual_feature=visual_feature,
            losses=losses,
            statistics=statistics,
            selected=None,
            common_descriptor=(
                common_output.common_descriptor
                if common_output is not None
                else None
            ),
        )
