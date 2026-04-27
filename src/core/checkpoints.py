# =============================================================
#
# ██╗  ██╗███████╗██╗  ██╗██╗ █████╗
# ██║  ██║██╔════╝██║ ██╔╝██║██╔══██╗
# ███████║█████╗  █████╔╝ ██║███████║
# ██╔══██║██╔══╝  ██╔═██╗ ██║██╔══██║
# ██║  ██║███████╗██║  ██╗██║██║  ██║
# ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝
#
# File        : checkpoints.py
# Project     : Crohn-s-Disease-AI-Segmentation-Audit
# Author      : Nicolas Dumetz
#
# Created     : Monday April 27 2026
#
# =============================================================
import os
import torch


# **************************************************************************** #
#                                                                              #
#                              Checkpoints                                     #
#                                                                              #
# **************************************************************************** #

def save_checkpoint(
    path,
    model,
    optimizer=None,
    epoch=None,
    metrics=None,
    scheduler=None,
    scaler=None,
    extra=None,
):
    output_dir = os.path.dirname(path)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "metrics": metrics or {},
    }

    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()

    if scaler is not None:
        checkpoint["scaler_state_dict"] = scaler.state_dict()

    if extra is not None:
        checkpoint["extra"] = extra

    torch.save(checkpoint, path)


# **************************************************************************** #
#                                                                              #
#                            Checkpoint Variants                               #
#                                                                              #
# **************************************************************************** #


def save_last_checkpoint(path, model, optimizer, epoch, metrics=None):
    save_checkpoint(
        path=path,
        model=model,
        optimizer=optimizer,
        epoch=epoch,
        metrics=metrics,
    )


def save_best_checkpoint(path, model, optimizer, epoch, best_score, metrics=None):
    checkpoint_metrics = dict(metrics or {})
    checkpoint_metrics["best_score"] = best_score

    save_checkpoint(
        path=path,
        model=model,
        optimizer=optimizer,
        epoch=epoch,
        metrics=checkpoint_metrics,
    )


# **************************************************************************** #
#                                                                              #
#                             Checkpoint Loading                               #
#                                                                              #
# **************************************************************************** #


def load_checkpoint(path, map_location=None):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    return torch.load(path, map_location=map_location)


def load_model_checkpoint(model, path, device=None, strict=True):
    checkpoint = load_checkpoint(path, map_location=device)
    state_dict = _get_model_state_dict(checkpoint)
    model.load_state_dict(state_dict, strict=strict)

    return checkpoint


def resume_from_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    device=None,
    strict=True,
    load_optimizer=True,
    load_scheduler=True,
    load_scaler=True,
):
    checkpoint = load_model_checkpoint(
        model=model,
        path=path,
        device=device,
        strict=strict,
    )

    if optimizer is not None and load_optimizer:
        _load_optional_state(
            target=optimizer,
            checkpoint=checkpoint,
            key="optimizer_state_dict",
            name="optimizer",
        )

    if scheduler is not None and load_scheduler:
        _load_optional_state(
            target=scheduler,
            checkpoint=checkpoint,
            key="scheduler_state_dict",
            name="scheduler",
        )

    if scaler is not None and load_scaler:
        _load_optional_state(
            target=scaler,
            checkpoint=checkpoint,
            key="scaler_state_dict",
            name="scaler",
        )

    epoch = checkpoint.get("epoch")
    next_epoch = epoch + 1 if isinstance(epoch, int) else None

    return {
        "checkpoint": checkpoint,
        "epoch": epoch,
        "next_epoch": next_epoch,
        "metrics": checkpoint.get("metrics", {}),
        "extra": checkpoint.get("extra", {}),
    }


# **************************************************************************** #
#                                                                              #
#                              Internal Helpers                                #
#                                                                              #
# **************************************************************************** #


def _get_model_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]

    return checkpoint


def _load_optional_state(target, checkpoint, key, name):
    if key not in checkpoint:
        raise KeyError(f"Checkpoint does not contain {name} state: {key}")

    target.load_state_dict(checkpoint[key])
