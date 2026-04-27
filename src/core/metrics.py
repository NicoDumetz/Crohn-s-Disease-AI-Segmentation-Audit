# =============================================================
#
# ██╗  ██╗███████╗██╗  ██╗██╗ █████╗
# ██║  ██║██╔════╝██║ ██╔╝██║██╔══██╗
# ███████║█████╗  █████╔╝ ██║███████║
# ██╔══██║██╔══╝  ██╔═██╗ ██║██╔══██║
# ██║  ██║███████╗██║  ██╗██║██║  ██║
# ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝
#
# File        : metrics.py
# Project     : Crohn-s-Disease-AI-Segmentation-Audit
# Author      : Nicolas Dumetz
#
# Created     : Monday April 27 2026
#
# =============================================================

import torch
from src.core.constants import DEFAULT_THRESHOLD, EPSILON

# **************************************************************************** #
#                                                                              #
#                                  Outputs                                     #
#                                                                              #
# **************************************************************************** #


def extract_logits(output):
    if isinstance(output, dict):
        if "logits" in output:
            return output["logits"]
        if "out" in output:
            return output["out"]

    if isinstance(output, (tuple, list)):
        return output[0]

    return output


def logits_to_probabilities(logits):
    if logits.ndim != 4:
        raise ValueError(f"Expected logits with shape [B, C, H, W], got: {tuple(logits.shape)}")

    if logits.shape[1] == 1:
        return torch.sigmoid(logits)

    if logits.shape[1] == 2:
        return torch.softmax(logits, dim=1)[:, 1:2]

    raise ValueError(f"Unsupported number of classes: {logits.shape[1]}")


# **************************************************************************** #
#                                                                              #
#                                  Targets                                     #
#                                                                              #
# **************************************************************************** #


def prepare_targets(targets):
    if targets.ndim == 3:
        targets = targets.unsqueeze(1)

    return targets.float()


def binarize_probabilities(probabilities, threshold=DEFAULT_THRESHOLD):
    return (probabilities >= threshold).float()


# **************************************************************************** #
#                                                                              #
#                            Segmentation Scores                               #
#                                                                              #
# **************************************************************************** #


def dice_score_from_masks(preds, targets, epsilon=EPSILON):
    preds = preds.float()
    targets = prepare_targets(targets)

    dims = (1, 2, 3)
    intersection = torch.sum(preds * targets, dim=dims)
    denominator = torch.sum(preds, dim=dims) + torch.sum(targets, dim=dims)

    dice = (2.0 * intersection + epsilon) / (denominator + epsilon)

    return dice.mean()


def iou_score_from_masks(preds, targets, epsilon=EPSILON):
    preds = preds.float()
    targets = prepare_targets(targets)

    dims = (1, 2, 3)
    intersection = torch.sum(preds * targets, dim=dims)
    union = torch.sum(preds, dim=dims) + torch.sum(targets, dim=dims) - intersection

    iou = (intersection + epsilon) / (union + epsilon)

    return iou.mean()


def precision_score_from_masks(preds, targets, epsilon=EPSILON):
    preds = preds.float()
    targets = prepare_targets(targets)

    dims = (1, 2, 3)
    true_positive = torch.sum(preds * targets, dim=dims)
    false_positive = torch.sum(preds * (1.0 - targets), dim=dims)

    precision = (true_positive + epsilon) / (true_positive + false_positive + epsilon)

    return precision.mean()


def recall_score_from_masks(preds, targets, epsilon=EPSILON):
    preds = preds.float()
    targets = prepare_targets(targets)

    dims = (1, 2, 3)
    true_positive = torch.sum(preds * targets, dim=dims)
    false_negative = torch.sum((1.0 - preds) * targets, dim=dims)

    recall = (true_positive + epsilon) / (true_positive + false_negative + epsilon)

    return recall.mean()


def pixel_accuracy_from_masks(preds, targets, epsilon=EPSILON):
    preds = preds.float()
    targets = prepare_targets(targets)

    correct = torch.sum(preds == targets)
    total = torch.numel(targets)

    return correct.float() / (total + epsilon)


# **************************************************************************** #
#                                                                              #
#                            Metric Aggregation                                #
#                                                                              #
# **************************************************************************** #


def compute_metrics_from_masks(preds, targets):
    metrics = {
        "dice": dice_score_from_masks(preds, targets).item(),
        "iou": iou_score_from_masks(preds, targets).item(),
        "precision": precision_score_from_masks(preds, targets).item(),
        "recall": recall_score_from_masks(preds, targets).item(),
        "accuracy": pixel_accuracy_from_masks(preds, targets).item(),
    }

    return metrics


def compute_metrics_from_logits(logits, targets, threshold=DEFAULT_THRESHOLD):
    logits = extract_logits(logits)
    probabilities = logits_to_probabilities(logits)
    preds = binarize_probabilities(probabilities, threshold)

    return compute_metrics_from_masks(preds, targets)


def validate_prediction_shape(preds, targets):
    if preds.shape != targets.shape:
        raise ValueError(
            f"Prediction/target shape mismatch: "
            f"preds={tuple(preds.shape)} targets={tuple(targets.shape)}"
        )


# **************************************************************************** #
#                                                                              #
#                            Segmentation Meter                                #
#                                                                              #
# **************************************************************************** #


class SegmentationMeter:
    def __init__(self, epsilon=EPSILON):
        self.epsilon = epsilon
        self.reset()

    def reset(self):
        self.tp = 0.0
        self.fp = 0.0
        self.fn = 0.0
        self.tn = 0.0

    def update(self, preds, targets):
        preds = preds.detach().float()
        targets = prepare_targets(targets).detach().float()

        validate_prediction_shape(preds, targets)

        self.tp += torch.sum(preds * targets).item()
        self.fp += torch.sum(preds * (1.0 - targets)).item()
        self.fn += torch.sum((1.0 - preds) * targets).item()
        self.tn += torch.sum((1.0 - preds) * (1.0 - targets)).item()

    def compute(self):
        dice = (2.0 * self.tp + self.epsilon) / (2.0 * self.tp + self.fp + self.fn + self.epsilon)
        iou = (self.tp + self.epsilon) / (self.tp + self.fp + self.fn + self.epsilon)
        precision = (self.tp + self.epsilon) / (self.tp + self.fp + self.epsilon)
        recall = (self.tp + self.epsilon) / (self.tp + self.fn + self.epsilon)
        return {
            "dice": dice,
            "iou": iou,
            "precision": precision,
            "recall": recall,
        }
