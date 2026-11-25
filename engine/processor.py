import logging
import math
import os
import time
from typing import Dict, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.cuda import amp
from torch.utils.tensorboard import SummaryWriter

from utils.meter import AverageMeter
from utils.metrics import R1_mAP, R1_mAP_eval
from modeling.coda.viz import get_viz_collector


def _temporary_common_gate_override(cfg, model):
    """Apply the reporting gate during validation without changing training."""
    test_gate = float(
        getattr(cfg.CODA, "COMMON_RETRIEVAL_TEST_GATE", -1.0)
    )
    if test_gate < 0.0:
        return None
    base_model = model.module if hasattr(model, "module") else model
    gate = getattr(base_model, "common_retrieval_gate", None)
    if gate is None:
        return None
    original = gate.detach().clone()
    if test_gate == 0.0:
        gate_logit = -20.0
    elif 0.0 < test_gate < 1.0:
        gate_logit = math.log(test_gate / (1.0 - test_gate))
    else:
        raise ValueError("COMMON_RETRIEVAL_TEST_GATE must be in [0, 1).")
    gate.data.fill_(gate_logit)
    return gate, original


def _restore_common_gate(override):
    if override is not None:
        gate, original = override
        gate.data.copy_(original)


def _is_coda_enabled(cfg) -> bool:
    """
    Check whether the current experiment uses CODA.
    """
    return (
        hasattr(cfg, "CODA")
        and bool(cfg.CODA.ENABLED)
    )


def _move_images_to_device(
    images: Dict[str, torch.Tensor],
    device,
) -> Dict[str, torch.Tensor]:
    """
    Move tri-modal images to the selected device.
    """
    return {
        "RGB": images["RGB"].to(device),
        "NI": images["NI"].to(device),
        "TI": images["TI"].to(device),
    }


def _move_text_to_device(
    text: Dict[str, torch.Tensor],
    device,
) -> Dict[str, torch.Tensor]:
    """
    Move tri-modal text annotations to the selected device.
    """
    return {
        "rgb_text": text["rgb_text"].to(device),
        "ni_text": text["ni_text"].to(device),
        "ti_text": text["ti_text"].to(device),
    }


def _sum_auxiliary_losses(
    auxiliary_losses: Dict[str, torch.Tensor],
    reference_tensor: torch.Tensor,
) -> torch.Tensor:
    """
    Sum all weighted auxiliary losses returned by CODAHead.

    Each individual CODA module has already multiplied its raw loss by
    the corresponding configuration weight. Therefore no additional
    weighting is applied here.
    """
    if not auxiliary_losses:
        return reference_tensor.new_zeros(())

    valid_losses = []

    for name, value in auxiliary_losses.items():
        if not torch.is_tensor(value):
            raise TypeError(
                f"Auxiliary loss '{name}' must be a Tensor, "
                f"but got {type(value)}."
            )

        if value.numel() != 1:
            raise ValueError(
                f"Auxiliary loss '{name}' must be scalar, "
                f"but received shape {tuple(value.shape)}."
            )

        if not torch.isfinite(value):
            raise FloatingPointError(
                f"Auxiliary loss '{name}' is not finite: "
                f"{value.detach().item()}."
            )

        valid_losses.append(value)

    if not valid_losses:
        return reference_tensor.new_zeros(())

    return torch.stack(valid_losses).sum()


def _compute_coda_training_loss(
    output: Dict[str, object],
    loss_fn,
    target: torch.Tensor,
    target_cam: torch.Tensor,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Calculate CODA training losses.

    Returns:
        total_loss:
            ReID loss plus all CODA auxiliary losses.

        reid_loss:
            ID classification and triplet loss.

        auxiliary_loss:
            HSIC, volume, OT, allocation and MoE regularization.
    """
    required_keys = {
        "score",
        "feature",
        "aux_losses",
    }

    missing_keys = required_keys.difference(output.keys())

    if missing_keys:
        raise KeyError(
            "CODA training output is missing keys: "
            f"{sorted(missing_keys)}."
        )

    score = output["score"]
    feature = output["feature"]
    auxiliary_losses = output["aux_losses"]

    if not torch.is_tensor(score):
        raise TypeError(
            f"CODA score must be Tensor, got {type(score)}."
        )

    if not torch.is_tensor(feature):
        raise TypeError(
            f"CODA feature must be Tensor, got {type(feature)}."
        )

    if not isinstance(auxiliary_losses, dict):
        raise TypeError(
            "CODA aux_losses must be a dictionary, "
            f"got {type(auxiliary_losses)}."
        )

    reid_loss = loss_fn(
        score=score,
        feat=feature,
        target=target,
        target_cam=target_cam,
    )

    auxiliary_loss = _sum_auxiliary_losses(
        auxiliary_losses=auxiliary_losses,
        reference_tensor=reid_loss,
    )

    total_loss = reid_loss + auxiliary_loss

    return total_loss, reid_loss, auxiliary_loss


def _compute_idea_training_loss(
    output,
    loss_fn,
    target: torch.Tensor,
    target_cam: torch.Tensor,
) -> torch.Tensor:
    """
    Preserve the original IDEA output and loss parsing behavior.
    """
    loss = 0

    if len(output) % 2 == 1:
        index = len(output) - 1

        for i in range(0, index, 2):
            loss_tmp = loss_fn(
                score=output[i],
                feat=output[i + 1],
                target=target,
                target_cam=target_cam,
            )
            loss = loss + loss_tmp

        if not isinstance(output[-1], dict):
            loss = loss + output[-1]

        else:
            num_region = output[-1]["num"]

            for i in range(num_region):
                loss = loss + (
                    1.0 / num_region
                ) * loss_fn(
                    score=output[-1][f"score_{i}"],
                    feat=output[-1][f"feat_{i}"],
                    target=target,
                    target_cam=target_cam,
                )

    else:
        for i in range(0, len(output), 2):
            loss_tmp = loss_fn(
                score=output[i],
                feat=output[i + 1],
                target=target,
                target_cam=target_cam,
            )
            loss = loss + loss_tmp

    return loss


def _extract_training_score(
    output,
    use_coda: bool,
) -> torch.Tensor:
    """
    Extract classification logits for training accuracy.
    """
    if use_coda:
        return output["score"]

    if isinstance(output, list):
        first_score = output[0]

        if isinstance(first_score, list):
            return first_score[0]

        return first_score

    return output[0]


def _write_coda_tensorboard(
    writer: SummaryWriter,
    output: Dict[str, object],
    global_step: int,
) -> None:
    """
    Write CODA losses and diagnostics to TensorBoard.
    """
    auxiliary_losses = output.get("aux_losses", {})
    statistics = output.get("statistics", {})

    for name, value in auxiliary_losses.items():
        if torch.is_tensor(value) and value.numel() == 1:
            writer.add_scalar(
                f"CODA/loss/{name}",
                value.detach().item(),
                global_step,
            )

    for name, value in statistics.items():
        if torch.is_tensor(value) and value.numel() == 1:
            writer.add_scalar(
                f"CODA/stat/{name}",
                value.detach().item(),
                global_step,
            )


def _build_evaluator(
    cfg,
    num_query,
):
    if cfg.DATASETS.NAMES == "MSVR310":
        return R1_mAP(
            num_query,
            max_rank=50,
            feat_norm=cfg.TEST.FEAT_NORM,
        )

    return R1_mAP_eval(
        num_query,
        max_rank=50,
        feat_norm=cfg.TEST.FEAT_NORM,
    )


def do_train(
    cfg,
    model,
    center_criterion,
    train_loader,
    val_loader,
    optimizer,
    optimizer_center,
    scheduler,
    loss_fn,
    num_query,
    local_rank,
):
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD

    device = "cuda"
    epochs = cfg.SOLVER.MAX_EPOCHS
    use_coda = _is_coda_enabled(cfg)

    logging.getLogger().setLevel(logging.INFO)

    logger_name = (
        "IDEA.train"
        if use_coda
        else "IDEA.train"
    )
    logger = logging.getLogger(logger_name)

    logger.info("start training")
    logger.info("CODA enabled: %s", use_coda)

    tensorboard_dir = os.path.join(
        "..",
        "runs",
        cfg.OUTPUT_DIR.rstrip("/").split("/")[-1],
    )

    writer = SummaryWriter(tensorboard_dir)

    if device:
        model.to(local_rank)

        if (
            torch.cuda.device_count() > 1
            and cfg.MODEL.DIST_TRAIN
        ):
            print(
                "Using {} GPUs for training".format(
                    torch.cuda.device_count()
                )
            )

            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[local_rank],
                find_unused_parameters=True,
            )

    loss_meter = AverageMeter()
    reid_loss_meter = AverageMeter()
    auxiliary_loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    evaluator = _build_evaluator(
        cfg=cfg,
        num_query=num_query,
    )

    scaler = amp.GradScaler()

    best_index = {
        "mAP": float(getattr(cfg.SOLVER, "MIN_BEST_MAP", 0.0)),
        "Rank-1": 0,
        "Rank-5": 0,
        "Rank-10": 0,
    }

    global_step = 0

    for epoch in range(1, epochs + 1):
        start_time = time.time()

        loss_meter.reset()
        reid_loss_meter.reset()
        auxiliary_loss_meter.reset()
        acc_meter.reset()

        scheduler.step(epoch)
        model.train()
        if bool(getattr(cfg.SOLVER, "FREEZE_BN_STATS", False)):
            for module in model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()

        for n_iter, (
            img,
            vid,
            target_cam,
            target_view,
            img_path,
            text,
        ) in enumerate(train_loader):
            global_step += 1

            optimizer.zero_grad()

            if optimizer_center is not None:
                optimizer_center.zero_grad()

            img = _move_images_to_device(
                images=img,
                device=device,
            )

            text = _move_text_to_device(
                text=text,
                device=device,
            )

            target = vid.to(device)
            target_cam = target_cam.to(device)
            target_view = target_view.to(device)

            with amp.autocast(enabled=True):
                output = model(
                    image=img,
                    text=text,
                    label=target,
                    cam_label=target_cam,
                    view_label=target_view,
                    writer=writer,
                    epoch=epoch,
                    img_path=img_path,
                )

                if use_coda:
                    if not isinstance(output, dict):
                        raise TypeError(
                            "CODA model must return a dictionary during "
                            f"training, but got {type(output)}."
                        )

                    (
                        loss,
                        reid_loss,
                        auxiliary_loss,
                    ) = _compute_coda_training_loss(
                        output=output,
                        loss_fn=loss_fn,
                        target=target,
                        target_cam=target_cam,
                    )

                else:
                    loss = _compute_idea_training_loss(
                        output=output,
                        loss_fn=loss_fn,
                        target=target,
                        target_cam=target_cam,
                    )

                    reid_loss = loss
                    auxiliary_loss = loss.detach().new_zeros(())

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite total loss at epoch {epoch}, "
                    f"iteration {n_iter + 1}: "
                    f"{loss.detach().item()}."
                )

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            from utils.retraining_health import record
            record(model, optimizer, epoch, global_step)
            scaler.step(optimizer)
            scaler.update()

            if (
                "center" in cfg.MODEL.METRIC_LOSS_TYPE
                and optimizer_center is not None
            ):
                for parameter in center_criterion.parameters():
                    if parameter.grad is not None:
                        parameter.grad.data *= (
                            1.0
                            / cfg.SOLVER.CENTER_LOSS_WEIGHT
                        )

                scaler.step(optimizer_center)
                scaler.update()

            score = _extract_training_score(
                output=output,
                use_coda=use_coda,
            )

            accuracy = (
                score.max(dim=1)[1] == target
            ).float().mean()

            batch_size = img["RGB"].shape[0]

            loss_meter.update(
                loss.detach().item(),
                batch_size,
            )

            reid_loss_meter.update(
                reid_loss.detach().item(),
                batch_size,
            )

            auxiliary_loss_meter.update(
                auxiliary_loss.detach().item(),
                batch_size,
            )

            acc_meter.update(
                accuracy.detach().item(),
                batch_size,
            )

            writer.add_scalar(
                "Train/total_loss",
                loss.detach().item(),
                global_step,
            )

            writer.add_scalar(
                "Train/reid_loss",
                reid_loss.detach().item(),
                global_step,
            )

            writer.add_scalar(
                "Train/auxiliary_loss",
                auxiliary_loss.detach().item(),
                global_step,
            )

            writer.add_scalar(
                "Train/accuracy",
                accuracy.detach().item(),
                global_step,
            )

            if use_coda:
                _write_coda_tensorboard(
                    writer=writer,
                    output=output,
                    global_step=global_step,
                )

            torch.cuda.synchronize()

            if (n_iter + 1) % log_period == 0:
                logger.info(
                    "Epoch[%d] Iteration[%d/%d] "
                    "Loss: %.4f, ReID: %.4f, Aux: %.4f, "
                    "Acc: %.4f, Base Lr: %.2e",
                    epoch,
                    n_iter + 1,
                    len(train_loader),
                    loss_meter.avg,
                    reid_loss_meter.avg,
                    auxiliary_loss_meter.avg,
                    acc_meter.avg,
                    scheduler._get_lr(epoch)[0],
                )

                if use_coda:
                    auxiliary_items = []

                    for name, value in output[
                        "aux_losses"
                    ].items():
                        auxiliary_items.append(
                            f"{name}={value.detach().item():.5f}"
                        )

                    logger.info(
                        "CODA losses: %s",
                        ", ".join(auxiliary_items),
                    )
                    statistic_items = []
                    for name, value in output[
                        "statistics"
                    ].items():
                        if torch.is_tensor(value) and value.numel() == 1:
                            statistic_items.append(
                                f"{name}={value.detach().item():.5f}"
                            )
                    logger.info(
                        "CODA statistics: %s",
                        ", ".join(statistic_items),
                    )

        end_time = time.time()

        time_per_batch = (
            end_time - start_time
        ) / max(n_iter + 1, 1)

        if not cfg.MODEL.DIST_TRAIN:
            logger.info(
                "Epoch %d done. Time per batch: %.3f[s] "
                "Speed: %.1f[samples/s]",
                epoch,
                time_per_batch,
                train_loader.batch_size / time_per_batch,
            )

        if epoch % checkpoint_period == 0:
            checkpoint_path = os.path.join(
                cfg.OUTPUT_DIR,
                f"{cfg.MODEL.NAME}_{epoch}.pth",
            )

            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    torch.save(
                        model.state_dict(),
                        checkpoint_path,
                    )
            else:
                torch.save(
                    model.state_dict(),
                    checkpoint_path,
                )

        get_viz_collector().reset_epoch()
        if epoch % eval_period == 0:
            gate_override = _temporary_common_gate_override(cfg, model)
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    mAP, cmc = training_neat_eval(
                        cfg=cfg,
                        model=model,
                        val_loader=val_loader,
                        device=device,
                        evaluator=evaluator,
                        epoch=epoch,
                        logger=logger,
                        writer=writer,
                    )
                else:
                    continue

            else:
                mAP, cmc = training_neat_eval(
                    cfg=cfg,
                    model=model,
                    val_loader=val_loader,
                    device=device,
                    evaluator=evaluator,
                    epoch=epoch,
                    logger=logger,
                    writer=writer,
                )
            _restore_common_gate(gate_override)

            dataset_name = str(cfg.DATASETS.NAMES)

            writer.add_scalar(
                f"{dataset_name}/mAP",
                mAP,
                epoch,
            )
            writer.add_scalar(
                f"{dataset_name}/Rank-1",
                cmc[0],
                epoch,
            )
            writer.add_scalar(
                f"{dataset_name}/Rank-5",
                cmc[4],
                epoch,
            )
            writer.add_scalar(
                f"{dataset_name}/Rank-10",
                cmc[9],
                epoch,
            )

            get_viz_collector().plot_and_save(epoch)
            if mAP >= best_index["mAP"]:
                best_index["mAP"] = mAP
                best_index["Rank-1"] = cmc[0]
                best_index["Rank-5"] = cmc[4]
                best_index["Rank-10"] = cmc[9]

                best_path = os.path.join(
                    cfg.OUTPUT_DIR,
                    f"{cfg.MODEL.NAME}_best.pth",
                )

                torch.save(
                    model.state_dict(),
                    best_path,
                )

            logger.info("~" * 50)

            if use_coda:
                logger.info(
                    "Metrics are based on the CODA feature."
                )
            else:
                logger.info(
                    "Metrics are based on the original IDEA feature."
                )

            logger.info("~" * 50)
            logger.info("Current mAP: %.1f%%", mAP * 100)
            logger.info(
                "Current Rank-1: %.1f%%",
                cmc[0] * 100,
            )
            logger.info(
                "Current Rank-5: %.1f%%",
                cmc[4] * 100,
            )
            logger.info(
                "Current Rank-10: %.1f%%",
                cmc[9] * 100,
            )
            logger.info("~" * 50)
            logger.info(
                "Best mAP: %.1f%%",
                best_index["mAP"] * 100,
            )
            logger.info(
                "Best Rank-1: %.1f%%",
                best_index["Rank-1"] * 100,
            )
            logger.info(
                "Best Rank-5: %.1f%%",
                best_index["Rank-5"] * 100,
            )
            logger.info(
                "Best Rank-10: %.1f%%",
                best_index["Rank-10"] * 100,
            )
            logger.info("~" * 50)

    writer.close()


def do_inference(
    cfg,
    model,
    val_loader,
    num_query,
    logger,
):
    device = "cuda"
    use_coda = _is_coda_enabled(cfg)

    logger.info("Enter inferencing")
    logger.info("CODA enabled: %s", use_coda)

    evaluator = _build_evaluator(
        cfg=cfg,
        num_query=num_query,
    )
    evaluator.reset()

    if device:
        if torch.cuda.device_count() > 1:
            print(
                "Using {} GPUs for inference".format(
                    torch.cuda.device_count()
                )
            )
            model = nn.DataParallel(model)

        model.to(device)

    model.eval()

    for (
        img,
        pid,
        camid,
        camids,
        target_view,
        imgpath,
        text,
    ) in val_loader:
        with torch.no_grad():
            img = _move_images_to_device(
                images=img,
                device=device,
            )

            text = _move_text_to_device(
                text=text,
                device=device,
            )

            camids = camids.to(device)
            sceneids = target_view
            target_view = target_view.to(device)

            feat = model(
                image=img,
                text=text,
                cam_label=camids,
                view_label=target_view,
                img_path=imgpath,
            )

            if use_coda:
                if not isinstance(feat, dict):
                    raise TypeError(
                        "CODA inference output must be a dictionary, "
                        f"but got {type(feat)}."
                    )

                if "CODA" not in feat:
                    raise KeyError(
                        "CODA inference output must contain key 'CODA'."
                    )

            if cfg.DATASETS.NAMES == "MSVR310":
                evaluator.update(
                    (
                        feat,
                        pid,
                        camid,
                        sceneids,
                        imgpath,
                    )
                )
            else:
                evaluator.update(
                    (
                        feat,
                        pid,
                        camid,
                        imgpath,
                    )
                )

    if use_coda:
        logger.info(
            "Current is CODA feature testing!"
        )

        mAP, cmc = compute_log(
            evaluator=evaluator,
            logger=logger,
            query=["CODA"],
            gallery=["CODA"],
        )

        return mAP, cmc

    sign = cfg.MODEL.DA

    if sign:
        logger.info(
            "Current is the local feature testing!"
        )

        compute_log(
            evaluator,
            logger,
            query=["T_RGB"],
            gallery=["T_RGB"],
        )
        compute_log(
            evaluator,
            logger,
            query=["T_NIR"],
            gallery=["T_NIR"],
        )
        compute_log(
            evaluator,
            logger,
            query=["T_TIR"],
            gallery=["T_TIR"],
        )
        compute_log(
            evaluator,
            logger,
            query=["T_RGB", "T_NIR"],
            gallery=["T_RGB", "T_NIR"],
        )
        compute_log(
            evaluator,
            logger,
            query=["T_RGB", "T_TIR"],
            gallery=["T_RGB", "T_TIR"],
        )
        compute_log(
            evaluator,
            logger,
            query=["T_NIR", "T_TIR"],
            gallery=["T_NIR", "T_TIR"],
        )
        compute_log(
            evaluator,
            logger,
            query=["T_RGB", "T_NIR", "T_TIR"],
            gallery=["T_RGB", "T_NIR", "T_TIR"],
        )
        compute_log(
            evaluator,
            logger,
            query=[
                "V_RGB",
                "V_NIR",
                "V_TIR",
                "T_RGB",
                "T_NIR",
                "T_TIR",
                "LOCAL",
            ],
            gallery=[
                "V_RGB",
                "V_NIR",
                "V_TIR",
                "T_RGB",
                "T_NIR",
                "T_TIR",
                "LOCAL",
            ],
        )
        compute_log(
            evaluator,
            logger,
            query=["LOCAL"],
            gallery=["LOCAL"],
        )
        compute_log(
            evaluator,
            logger,
            query=["LOCAL_v"],
            gallery=["LOCAL_v"],
        )

        mAP, cmc = compute_log(
            evaluator,
            logger,
            query=["LOCAL_t"],
            gallery=["LOCAL_t"],
        )

    else:
        compute_log(
            evaluator,
            logger,
            query=[
                "V_RGB",
                "V_NIR",
                "V_TIR",
                "T_RGB",
                "T_NIR",
                "T_TIR",
            ],
            gallery=[
                "V_RGB",
                "V_NIR",
                "V_TIR",
                "T_RGB",
                "T_NIR",
                "T_TIR",
            ],
        )

        mAP, cmc = compute_log(
            evaluator,
            logger,
            query=["V_RGB", "V_NIR", "V_TIR"],
            gallery=["V_RGB", "V_NIR", "V_TIR"],
        )

    return mAP, cmc


def compute_log(
    evaluator,
    logger,
    query,
    gallery,
    epoch=0,
):
    logger.info(
        "Search Pattern --> Query: %s => Gallery: %s",
        str(query),
        str(gallery),
    )

    cmc, mAP, _, _, _, _, _ = evaluator.compute(
        query=query,
        gallery=gallery,
    )

    logger.info(
        "Validation Results - Epoch: %s",
        epoch,
    )
    logger.info("mAP: %.1f%%", mAP * 100)

    for rank in [1, 5, 10]:
        logger.info(
            "CMC curve, Rank-%-3d:%.1f%%",
            rank,
            cmc[rank - 1] * 100,
        )

    logger.info("~" * 50)
    torch.cuda.empty_cache()

    return mAP, cmc


def training_neat_eval(
    cfg,
    model,
    val_loader,
    device,
    evaluator,
    epoch,
    logger,
    return_pattern=1,
    writer=None,
):
    use_coda = _is_coda_enabled(cfg)

    evaluator.reset()
    model.eval()

    for (
        img,
        pid,
        camid,
        camids,
        target_view,
        imgpath,
        text,
    ) in val_loader:
        with torch.no_grad():
            img = _move_images_to_device(
                images=img,
                device=device,
            )

            text = _move_text_to_device(
                text=text,
                device=device,
            )

            camids = camids.to(device)
            sceneids = target_view
            target_view = target_view.to(device)

            feat = model(
                image=img,
                text=text,
                cam_label=camids,
                view_label=target_view,
                return_pattern=return_pattern,
                img_path=imgpath,
                writer=writer,
                epoch=epoch,
            )

            if use_coda:
                if not isinstance(feat, dict):
                    raise TypeError(
                        "CODA evaluation output must be a dictionary, "
                        f"but got {type(feat)}."
                    )

                if "CODA" not in feat:
                    raise KeyError(
                        "CODA evaluation output must contain key 'CODA'."
                    )

            if cfg.DATASETS.NAMES == "MSVR310":
                evaluator.update(
                    (
                        feat,
                        pid,
                        camid,
                        sceneids,
                        imgpath,
                    )
                )
            else:
                evaluator.update(
                    (
                        feat,
                        pid,
                        camid,
                        imgpath,
                    )
                )

    if use_coda:
        logger.info(
            "Current is CODA feature testing!"
        )

        return compute_log(
            evaluator=evaluator,
            logger=logger,
            query=["CODA"],
            gallery=["CODA"],
            epoch=epoch,
        )

    logger.info(
        "Current is the combine feature testing!"
    )

    mAP, cmc = compute_log(
        evaluator=evaluator,
        logger=logger,
        query=[
            "V_RGB",
            "V_NIR",
            "V_TIR",
            "T_RGB",
            "T_NIR",
            "T_TIR",
        ],
        gallery=[
            "V_RGB",
            "V_NIR",
            "V_TIR",
            "T_RGB",
            "T_NIR",
            "T_TIR",
        ],
        epoch=epoch,
    )

    compute_log(
        evaluator=evaluator,
        logger=logger,
        query=["V_RGB", "V_NIR", "V_TIR"],
        gallery=["V_RGB", "V_NIR", "V_TIR"],
        epoch=epoch,
    )

    compute_log(
        evaluator=evaluator,
        logger=logger,
        query=["T_RGB", "T_NIR", "T_TIR"],
        gallery=["T_RGB", "T_NIR", "T_TIR"],
        epoch=epoch,
    )

    compute_log(
        evaluator,
        logger,
        query=["V_RGB"],
        gallery=["V_RGB"],
        epoch=epoch,
    )
    compute_log(
        evaluator,
        logger,
        query=["V_NIR"],
        gallery=["V_NIR"],
        epoch=epoch,
    )
    compute_log(
        evaluator,
        logger,
        query=["V_TIR"],
        gallery=["V_TIR"],
        epoch=epoch,
    )
    compute_log(
        evaluator,
        logger,
        query=["T_RGB"],
        gallery=["T_RGB"],
        epoch=epoch,
    )
    compute_log(
        evaluator,
        logger,
        query=["T_NIR"],
        gallery=["T_NIR"],
        epoch=epoch,
    )
    compute_log(
        evaluator,
        logger,
        query=["T_TIR"],
        gallery=["T_TIR"],
        epoch=epoch,
    )

    if cfg.MODEL.DA:
        logger.info(
            "Current is the local feature testing!"
        )

        compute_log(
            evaluator,
            logger,
            query=[
                "V_RGB",
                "V_NIR",
                "V_TIR",
                "T_RGB",
                "T_NIR",
                "T_TIR",
                "LOCAL",
            ],
            gallery=[
                "V_RGB",
                "V_NIR",
                "V_TIR",
                "T_RGB",
                "T_NIR",
                "T_TIR",
                "LOCAL",
            ],
            epoch=epoch,
        )

        compute_log(
            evaluator,
            logger,
            query=["LOCAL"],
            gallery=["LOCAL"],
            epoch=epoch,
        )

        compute_log(
            evaluator,
            logger,
            query=["LOCAL_v"],
            gallery=["LOCAL_v"],
            epoch=epoch,
        )

        mAP, cmc = compute_log(
            evaluator,
            logger,
            query=["LOCAL_t"],
            gallery=["LOCAL_t"],
            epoch=epoch,
        )

    return mAP, cmc
