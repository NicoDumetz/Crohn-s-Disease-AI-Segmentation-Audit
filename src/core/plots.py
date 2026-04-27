# =============================================================
#
# ██╗  ██╗███████╗██╗  ██╗██╗ █████╗
# ██║  ██║██╔════╝██║ ██╔╝██║██╔══██╗
# ███████║█████╗  █████╔╝ ██║███████║
# ██╔══██║██╔══╝  ██╔═██╗ ██║██╔══██║
# ██║  ██║███████╗██║  ██╗██║██║  ██║
# ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝
#
# File        : plots.py
# Project     : Crohn-s-Disease-AI-Segmentation-Audit
# Author      : Nicolas Dumetz
#
# Created     : Monday April 27 2026
#
# =============================================================

import os
import matplotlib.pyplot as plt
import pandas as pd


# **************************************************************************** #
#                                                                              #
#                             Training Curves                                  #
#                                                                              #
# **************************************************************************** #


def plot_loss_curve(metrics_csv_path, output_path):
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(metrics_csv_path)

    plt.figure()
    plt.plot(df["epoch"], df["train_loss"], label="Train Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_dice_curve(metrics_csv_path, output_path):
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(metrics_csv_path)

    plt.figure()
    plt.plot(df["epoch"], df["train_dice"], label="Train Dice")
    plt.plot(df["epoch"], df["val_dice"], label="Val Dice")
    plt.xlabel("Epoch")
    plt.ylabel("Dice")
    plt.title("Train vs Validation Dice")
    plt.legend()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_val_iou_curve(metrics_csv_path, output_path):
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(metrics_csv_path)

    plt.figure()
    plt.plot(df["epoch"], df["val_iou"], label="Val IoU")
    plt.xlabel("Epoch")
    plt.ylabel("IoU")
    plt.title("Validation IoU")
    plt.legend()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_val_precision_recall_curve(metrics_csv_path, output_path):
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(metrics_csv_path)

    plt.figure()
    plt.plot(df["epoch"], df["val_precision"], label="Val Precision")
    plt.plot(df["epoch"], df["val_recall"], label="Val Recall")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("Validation Precision vs Recall")
    plt.legend()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def generate_training_plots(metrics_csv_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    plot_loss_curve(metrics_csv_path, os.path.join(output_dir, "loss_per_epoch.png"))
    plot_dice_curve(metrics_csv_path, os.path.join(output_dir, "dice_train_val.png"))
    plot_val_iou_curve(metrics_csv_path, os.path.join(output_dir, "val_iou_per_epoch.png"))
    plot_val_precision_recall_curve(
        metrics_csv_path,
        os.path.join(output_dir, "val_precision_recall.png"),
    )


# **************************************************************************** #
#                                                                              #
#                            Threshold Plots                                   #
#                                                                              #
# **************************************************************************** #


def plot_threshold_metrics(results, output_path, best_threshold):
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    thresholds = []
    dice_values = []
    precision_values = []
    recall_values = []

    for threshold, metrics in results.items():
        thresholds.append(float(threshold))
        dice_values.append(metrics["dice"])
        precision_values.append(metrics["precision"])
        recall_values.append(metrics["recall"])

    plt.figure()
    plt.plot(thresholds, dice_values, label="Dice")
    plt.plot(thresholds, precision_values, label="Precision")
    plt.plot(thresholds, recall_values, label="Recall")
    plt.axvline(best_threshold, linestyle="--", label=f"Best threshold = {best_threshold:.1f}")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Threshold Analysis")
    plt.legend()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
