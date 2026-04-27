# =============================================================
#
# ██╗  ██╗███████╗██╗  ██╗██╗ █████╗
# ██║  ██║██╔════╝██║ ██╔╝██║██╔══██╗
# ███████║█████╗  █████╔╝ ██║███████║
# ██╔══██║██╔══╝  ██╔═██╗ ██║██╔══██║
# ██║  ██║███████╗██║  ██╗██║██║  ██║
# ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝
#
# File        : run_control.py
# Project     : Crohn-s-Disease-AI-Segmentation-Audit
# Author      : Nicolas Dumetz
#
# Created     : Monday April 27 2026
#
# =============================================================

import os
import torch
from src.core.paths import finalize_run, save_json
from src.core.plots import generate_training_plots, plot_threshold_metrics
from src.core.threshold import evaluate_thresholds, find_best_threshold


# **************************************************************************** #
#                                                                              #
#                              Checkpoints                                     #
#                                                                              #
# **************************************************************************** #


def load_checkpoint_for_final_eval(model, paths, device):
    best_path = paths["best_checkpoint"]
    last_path = paths["last_checkpoint"]
    checkpoint_path = None
    if os.path.exists(best_path):
        checkpoint_path = best_path
    elif os.path.exists(last_path):
        checkpoint_path = last_path
    if checkpoint_path is None:
        return model, None
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, checkpoint_path


# **************************************************************************** #
#                                                                              #
#                            Final Evaluation                                  #
#                                                                              #
# **************************************************************************** #


def run_final_evaluation(
    model,
    test_loader,
    device,
    paths,
    thresholds,
    selection_metric,
    logger=None,
):
    model, checkpoint_path = load_checkpoint_for_final_eval(model, paths, device)
    if logger is not None:
        logger.log("")
        logger.log("Starting final threshold evaluation...")
        logger.log(f"Checkpoint used: {checkpoint_path}")
    threshold_results = evaluate_thresholds(
        model=model,
        loader=test_loader,
        device=device,
        thresholds=thresholds,
    )
    best_threshold, best_value = find_best_threshold(
        results=threshold_results,
        metric=selection_metric,
    )
    save_json(threshold_results, paths["threshold_results"])
    plot_threshold_metrics(
        results=threshold_results,
        output_path=paths["threshold_plot"],
        best_threshold=best_threshold,
    )
    if logger is not None:
        logger.log(f"Best threshold: {best_threshold}")
        logger.log(f"Best {selection_metric}: {best_value:.4f}")
        logger.log(f"Threshold results saved to: {paths['threshold_results']}")
        logger.log(f"Threshold plot saved to: {paths['threshold_plot']}")

    return threshold_results, best_threshold, best_value


# **************************************************************************** #
#                                                                              #
#                              Run Finalization                                #
#                                                                              #
# **************************************************************************** #


def finalize_training_run(
    model,
    test_loader,
    device,
    paths,
    thresholds,
    selection_metric,
    logger=None,
):
    if os.path.exists(paths["metrics_csv"]):
        generate_training_plots(
            metrics_csv_path=paths["metrics_csv"],
            output_dir=paths["curves_dir"],
        )

    threshold_results, best_threshold, best_value = run_final_evaluation(
        model=model,
        test_loader=test_loader,
        device=device,
        paths=paths,
        thresholds=thresholds,
        selection_metric=selection_metric,
        logger=logger,
    )

    archive_path = finalize_run(paths)

    if logger is not None and archive_path is not None:
        logger.log(f"Run archive saved to: {archive_path}")

    return {
        "threshold_results": threshold_results,
        "best_threshold": best_threshold,
        "best_value": best_value,
        "archive_path": archive_path,
    }
