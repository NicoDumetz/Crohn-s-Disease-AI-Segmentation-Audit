# =============================================================
#
# ██╗  ██╗███████╗██╗  ██╗██╗ █████╗
# ██║  ██║██╔════╝██║ ██╔╝██║██╔══██╗
# ███████║█████╗  █████╔╝ ██║███████║
# ██╔══██║██╔══╝  ██╔═██╗ ██║██╔══██║
# ██║  ██║███████╗██║  ██╗██║██║  ██║
# ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝
#
# File        : evaluator.py
# Project     : Crohn-s-Disease-AI-Segmentation-Audit
# Author      : Nicolas Dumetz
#
# Created     : Monday April 27 2026
#
# =============================================================

import torch
from src.core.constants import DEFAULT_THRESHOLD
from src.core.metrics import (
    SegmentationMeter,
    extract_logits,
    logits_to_probabilities,
    binarize_probabilities,
    compute_metrics_from_masks,
)


# **************************************************************************** #
#                                                                              #
#                                  Batches                                     #
#                                                                              #
# **************************************************************************** #


def move_batch_to_device(batch, device):
    images, masks, labels, names = batch
    images = images.to(device, non_blocking=True)
    masks = masks.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    return images, masks, labels, names


# **************************************************************************** #
#                                                                              #
#                                Evaluation                                    #
#                                                                              #
# **************************************************************************** #


def evaluate_model(model, loader, device, threshold=DEFAULT_THRESHOLD, return_per_image=False):
    model.eval()
    meter = SegmentationMeter()
    per_image_results = []
    with torch.no_grad():
        for batch in loader:
            images, masks, labels, names = move_batch_to_device(batch, device)
            outputs = model(images)
            logits = extract_logits(outputs)
            probabilities = logits_to_probabilities(logits)
            preds = binarize_probabilities(probabilities, threshold)

            meter.update(preds, masks)

            if return_per_image:
                batch_results = compute_per_image_metrics(preds, masks, names)
                per_image_results.extend(batch_results)

    results = meter.compute()

    if return_per_image:
        return results, per_image_results

    return results


# **************************************************************************** #
#                                                                              #
#                             Per-image Metrics                                #
#                                                                              #
# **************************************************************************** #


def compute_per_image_metrics(preds, masks, names, labels=None):
    results = []
    for index, name in enumerate(names):
        pred = preds[index : index + 1]
        mask = masks[index : index + 1]
        metrics = compute_metrics_from_masks(pred, mask)
        pred_pixels = int(pred.sum().item())
        target_pixels = int(mask.sum().item())
        row = {
            "name": name,
            "dice": metrics["dice"],
            "iou": metrics["iou"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "pred_positive": int(pred_pixels > 0),
            "target_positive": int(target_pixels > 0),
            "pred_pixels": pred_pixels,
            "target_pixels": target_pixels,
        }
        if labels is not None:
            row["label"] = float(labels[index].detach().cpu().item())
        results.append(row)
    return results


# **************************************************************************** #
#                                                                              #
#                                Prediction                                    #
#                                                                              #
# **************************************************************************** #


def predict_batch(model, images, device, threshold=DEFAULT_THRESHOLD):
    model.eval()

    with torch.no_grad():
        images = images.to(device, non_blocking=True)
        outputs = model(images)
        logits = extract_logits(outputs)
        probabilities = logits_to_probabilities(logits)
        preds = binarize_probabilities(probabilities, threshold)

    return probabilities, preds
