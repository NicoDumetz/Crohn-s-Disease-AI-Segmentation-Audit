# =============================================================
#
# ██╗  ██╗███████╗██╗  ██╗██╗ █████╗
# ██║  ██║██╔════╝██║ ██╔╝██║██╔══██╗
# ███████║█████╗  █████╔╝ ██║███████║
# ██╔══██║██╔══╝  ██╔═██╗ ██║██╔══██║
# ██║  ██║███████╗██║  ██╗██║██║  ██║
# ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝
#
# File        : reporting.py
# Project     : Crohn-s-Disease-AI-Segmentation-Audit
# Author      : Nicolas Dumetz
#
# Created     : Monday April 27 2026
#
# =============================================================

import os
from datetime import datetime, timezone
from src.core.paths import save_csv, save_json, write_text


# **************************************************************************** #
#                                                                              #
#                              Report Builder                                  #
#                                                                              #
# **************************************************************************** #


def build_run_report(
    config=None,
    paths=None,
    threshold_results=None,
    best_threshold=None,
    best_value=None,
    final_metrics=None,
    dataset_report=None,
    checkpoint_path=None,
    archive_path=None,
    extra=None,
):
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": config or {},
        "paths": paths or {},
        "checkpoint_path": checkpoint_path,
        "final_metrics": final_metrics or {},
        "threshold_analysis": {
            "best_threshold": best_threshold,
            "best_value": best_value,
            "results": threshold_results or {},
        },
        "dataset": dataset_report or {},
        "archive_path": archive_path,
    }

    if extra:
        report["extra"] = extra

    return report


# **************************************************************************** #
#                                                                              #
#                            Report Serialization                              #
#                                                                              #
# **************************************************************************** #


def save_run_report(report, output_path):
    save_json(_json_safe(report), output_path)
    return output_path


def save_report_summary(report, output_path):
    write_text(format_run_summary(report), output_path)
    return output_path


def save_per_image_results(rows, output_path):
    if not rows:
        save_csv([], output_path, fieldnames=_per_image_fieldnames())
    else:
        save_csv(rows, output_path)

    return output_path


# **************************************************************************** #
#                                                                              #
#                                Formatting                                    #
#                                                                              #
# **************************************************************************** #


def format_run_summary(report):
    threshold = report.get("threshold_analysis", {})
    final_metrics = report.get("final_metrics", {})
    dataset = report.get("dataset", {})

    lines = [
        f"Created at: {report.get('created_at')}",
        f"Checkpoint: {report.get('checkpoint_path')}",
        f"Best threshold: {threshold.get('best_threshold')}",
        f"Best value: {threshold.get('best_value')}",
        "",
        "Final metrics:",
    ]

    if final_metrics:
        for key, value in final_metrics.items():
            lines.append(f"  {key}: {value}")
    else:
        lines.append("  none")

    if dataset:
        summary = dataset.get("summary", {})
        lines.extend(
            [
                "",
                "Dataset summary:",
                f"  status: {'OK' if dataset.get('ok') else 'ISSUES FOUND'}",
                f"  images: {summary.get('images')}",
                f"  masks: {summary.get('masks')}",
                f"  missing_masks: {summary.get('missing_masks')}",
                f"  shape_mismatches: {summary.get('shape_mismatches')}",
                f"  unknown_labels: {summary.get('unknown_labels')}",
            ]
        )

    archive_path = report.get("archive_path")
    if archive_path:
        lines.extend(["", f"Archive: {archive_path}"])

    return "\n".join(lines) + "\n"


# **************************************************************************** #
#                                                                              #
#                             Report Artifacts                                 #
#                                                                              #
# **************************************************************************** #


def save_training_artifacts_report(
    output_dir,
    report,
    per_image_results=None,
    report_name="run_report.json",
    summary_name="run_summary.txt",
    per_image_name="per_image_metrics.csv",
):
    os.makedirs(output_dir, exist_ok=True)

    outputs = {
        "report": save_run_report(report, os.path.join(output_dir, report_name)),
        "summary": save_report_summary(report, os.path.join(output_dir, summary_name)),
    }

    if per_image_results is not None:
        outputs["per_image"] = save_per_image_results(
            per_image_results,
            os.path.join(output_dir, per_image_name),
        )

    return outputs


# **************************************************************************** #
#                                                                              #
#                              Internal Helpers                                #
#                                                                              #
# **************************************************************************** #


def _per_image_fieldnames():
    return [
        "name",
        "dice",
        "iou",
        "precision",
        "recall",
        "pred_positive",
        "target_positive",
        "pred_pixels",
        "target_pixels",
        "label",
    ]


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value
