import torch


def make_optimizer(cfg, model, center_criterion):
    # Read deformable_fusion constant LR from config if defined, default 5e-5
    deformable_lr = float(getattr(cfg.SOLVER, "DEFORMABLE_LR", 5e-5))
    common_lr = float(getattr(cfg.SOLVER, "COMMON_LR", 1e-4))
    soft_denoise_lr = float(
        getattr(cfg.SOLVER, "SOFT_DENOISE_LR", 1e-4)
    )

    params = []
    stage2_indices = []
    print("~" * 50)
    print(f"Initializing optimizer with parameter-group LR:")
    print(f"Base LR: {cfg.SOLVER.BASE_LR:.2e}")
    use_coda_optimizer = str(cfg.MODEL.NAME).upper() == "CODA"
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        weight_decay = cfg.SOLVER.WEIGHT_DECAY
        is_stage2 = False
        if not use_coda_optimizer:
            # Preserve the optimizer semantics of the original IDEA baseline.
            # CODA needs module-specific learning rates, while IDEA applies the
            # ViT fine-tuning factor to the full model (except optional FC heads).
            lr = cfg.SOLVER.BASE_LR
            if "bias" in key:
                lr = cfg.SOLVER.BASE_LR * cfg.SOLVER.BIAS_LR_FACTOR
                weight_decay = cfg.SOLVER.WEIGHT_DECAY_BIAS
            if (
                cfg.MODEL.TRANSFORMER_TYPE == "ViT-B-16"
                and not cfg.MODEL.FROZEN
            ):
                lr = cfg.SOLVER.BASE_LR * 0.01
            if (
                cfg.SOLVER.LARGE_FC_LR
                and ("classifier" in key or "arcface" in key)
            ):
                lr = cfg.SOLVER.BASE_LR * 2
            params.append({
                "params": [value],
                "lr": lr,
                "weight_decay": weight_decay,
                "is_stage2": False,
            })
            print(f"{key}: lr={lr:.2e}, wd={weight_decay:.2e}")
            continue
        if "soft_token_modulation" in key:
            lr = soft_denoise_lr
            if "bias" in key:
                weight_decay = cfg.SOLVER.WEIGHT_DECAY_BIAS
        elif (
            "common_funnel" in key
            or "property_expert_router" in key
            or "common_to_feature" in key
            or "common_residual_gate" in key
            or "common_bottleneck" in key
            or "common_classifier" in key
            or "common_retrieval_projection" in key
            or "common_retrieval_gate" in key
            or "common_dme_gate" in key
            or "global_residual_gate" in key
        ):
            lr = common_lr
            if "bias" in key:
                weight_decay = cfg.SOLVER.WEIGHT_DECAY_BIAS
        elif "BACKBONE" in key or "base.visual" in key:
            lr = cfg.SOLVER.BASE_LR * 0.01
            if "bias" in key:
                weight_decay = cfg.SOLVER.WEIGHT_DECAY_BIAS
        elif "bias" in key:
            lr = cfg.SOLVER.BASE_LR
            weight_decay = cfg.SOLVER.WEIGHT_DECAY_BIAS
        elif "deformable_fusion" in key:
            # Stage2 modules: constant LR (will NOT follow cosine decay)
            lr = deformable_lr
            is_stage2 = True
        else:
            lr = cfg.SOLVER.BASE_LR
        params.append({
            "params": [value],
            "lr": lr,
            "weight_decay": weight_decay,
            "is_stage2": is_stage2,
            "decoupled_weight_decay": "common_funnel.decoder_attention." in key,
        })
        print(f"{key}: lr={lr:.2e}, wd={weight_decay:.2e}{' [CONSTANT]' if is_stage2 else ''}")
    print("~" * 50)

    if cfg.SOLVER.OPTIMIZER_NAME == "SGD":
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params, momentum=cfg.SOLVER.MOMENTUM)
    elif cfg.SOLVER.OPTIMIZER_NAME == "AdamW":
        optimizer = torch.optim.AdamW(params, lr=cfg.SOLVER.BASE_LR, weight_decay=cfg.SOLVER.WEIGHT_DECAY)
    else:
        optimizer = getattr(torch.optim, cfg.SOLVER.OPTIMIZER_NAME)(params)
    optimizer_center = torch.optim.SGD(center_criterion.parameters(), lr=cfg.SOLVER.CENTER_LR)
    return optimizer, optimizer_center
