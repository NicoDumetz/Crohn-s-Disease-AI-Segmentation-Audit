# =============================================================
#
# ██╗  ██╗███████╗██╗  ██╗██╗ █████╗
# ██║  ██║██╔════╝██║ ██╔╝██║██╔══██╗
# ███████║█████╗  █████╔╝ ██║███████║
# ██╔══██║██╔══╝  ██╔═██╗ ██║██╔══██║
# ██║  ██║███████╗██║  ██╗██║██║  ██║
# ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝
#
# File        : threshold.py
# Project     : Crohn-s-Disease-AI-Segmentation-Audit
# Author      : Nicolas Dumetz
#
# Created     : Monday April 27 2026
#
# =============================================================

import json
import os
import torch

from src.core.constants import DEFAULT_THRESHOLDS
from src.core.metrics import (
    SegmentationMeter,
    extract_logits,
    logits_to_probabilities,
    binarize_probabilities,
)


# **************************************************************************** #
#                                                                              #
#                            Threshold Analysis                                #
#                                                                              #
# **************************************************************************** #


def evaluate_thresholds(model, loader, device, thresholds=None):
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    model.eval()
    meters = {float(threshold): SegmentationMeter() for threshold in thresholds}

    with torch.no_grad():
        for batch in loader:
            images, masks, labels, names = batch
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            outputs = model(images)
            logits = extract_logits(outputs)
            probabilities = logits_to_probabilities(logits)

            for threshold in thresholds:
                threshold = float(threshold)
                preds = binarize_probabilities(probabilities, threshold)
                meters[threshold].update(preds, masks)

    results = {}

    for threshold, meter in meters.items():
        results[str(threshold)] = meter.compute()

    return results


def find_best_threshold(results, metric="dice"):
    best_threshold = None
    best_value = -1.0

    for threshold, values in results.items():
        value = values[metric]

        if value > best_value:
            best_value = value
            best_threshold = float(threshold)

    return best_threshold, best_value


# **************************************************************************** #
#                                                                              #
#                              Serialization                                   #
#                                                                              #
# **************************************************************************** #


def save_threshold_results(results, output_path):
    output_dir = os.path.dirname(output_path)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)


# **************************************************************************** #
#                                                                              #
#                                Display                                       #
#                                                                              #
# **************************************************************************** #


def print_threshold_table(results):
    header = f"{'Threshold':<10} | {'Dice':<8} | {'IoU':<8} | {'Precision':<10} | {'Recall':<8}"
    separator = "-" * len(header)

    print(header)
    print(separator)

    for threshold, values in results.items():
        dice = values["dice"] * 100
        iou = values["iou"] * 100
        precision = values["precision"] * 100
        recall = values["recall"] * 100

        print(
            f"{float(threshold):<10.1f} | "
            f"{dice:<8.2f} | "
            f"{iou:<8.2f} | "
            f"{precision:<10.2f} | "
            f"{recall:<8.2f}"
        )
