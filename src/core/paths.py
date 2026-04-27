# =============================================================
#
# ██╗  ██╗███████╗██╗  ██╗██╗ █████╗
# ██║  ██║██╔════╝██║ ██╔╝██║██╔══██╗
# ███████║█████╗  █████╔╝ ██║███████║
# ██╔══██║██╔══╝  ██╔═██╗ ██║██╔══██║
# ██║  ██║███████╗██║  ██╗██║██║  ██║
# ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝
#
# File        : paths.py
# Project     : Crohn-s-Disease-AI-Segmentation-Audit
# Author      : Nicolas Dumetz
#
# Created     : Monday April 27 2026
#
# =============================================================

import csv
import json
import os
import shutil
from pathlib import Path
from src.core.constants import (
    DEFAULT_RAW_LOG,
    DEFAULT_METRICS_CSV,
    DEFAULT_CONFIG_USED,
    DEFAULT_CHECKPOINTS_DIR,
    DEFAULT_CURVES_DIR,
    DEFAULT_THRESHOLD_DIR,
    DEFAULT_INDEPENDENT_DIR,
    DEFAULT_PREDICTIONS_DIR,
    DEFAULT_LAST_CHECKPOINT,
    DEFAULT_BEST_CHECKPOINT,
    DEFAULT_THRESHOLD_RESULTS,
    DEFAULT_THRESHOLD_PLOT,
    DEFAULT_ZIP_NAME,
)


# **************************************************************************** #
#                                                                              #
#                              Directories                                     #
#                                                                              #
# **************************************************************************** #


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)

    return str(path)


def resolve_path(path, root_dir=None):
    if path is None:
        return None

    path = Path(path)

    if path.is_absolute():
        return str(path)

    if root_dir is None:
        root_dir = Path.cwd()

    return str(Path(root_dir) / path)


# **************************************************************************** #
#                                                                              #
#                              Output Paths                                    #
#                                                                              #
# **************************************************************************** #


def build_output_paths(output_config):
    run_dir = output_config.get("run_dir")
    zip_results = bool(output_config.get("zip_results", False))

    if run_dir is None:
        raise KeyError("Missing required output key: output.run_dir")

    run_dir = resolve_path(run_dir)

    paths = {
        "run_dir": run_dir,
        "raw_log": _get_output_path(output_config, "raw_log", DEFAULT_RAW_LOG, run_dir),
        "metrics_csv": _get_output_path(output_config, "metrics_csv", DEFAULT_METRICS_CSV, run_dir),
        "config_used": _get_output_path(output_config, "config_used", DEFAULT_CONFIG_USED, run_dir),
        "checkpoints_dir": _get_output_path(
            output_config,
            "checkpoints_dir",
            DEFAULT_CHECKPOINTS_DIR,
            run_dir,
        ),
        "curves_dir": _get_output_path(output_config, "curves_dir", DEFAULT_CURVES_DIR, run_dir),
        "threshold_dir": _get_output_path(
            output_config,
            "threshold_dir",
            DEFAULT_THRESHOLD_DIR,
            run_dir,
        ),
        "independent_dir": _get_output_path(
            output_config,
            "independent_dir",
            DEFAULT_INDEPENDENT_DIR,
            run_dir,
        ),
        "predictions_dir": _get_output_path(
            output_config,
            "predictions_dir",
            DEFAULT_PREDICTIONS_DIR,
            run_dir,
        ),
        "last_checkpoint": _get_output_path(
            output_config,
            "last_checkpoint",
            DEFAULT_LAST_CHECKPOINT,
            run_dir,
        ),
        "best_checkpoint": _get_output_path(
            output_config,
            "best_checkpoint",
            DEFAULT_BEST_CHECKPOINT,
            run_dir,
        ),
        "threshold_results": _get_output_path(
            output_config,
            "threshold_results",
            DEFAULT_THRESHOLD_RESULTS,
            run_dir,
        ),
        "threshold_plot": _get_output_path(
            output_config,
            "threshold_plot",
            DEFAULT_THRESHOLD_PLOT,
            run_dir,
        ),
        "zip_results": zip_results,
        "zip_path": _get_zip_path(output_config, run_dir),
    }

    return paths


def _get_output_path(output_config, key, default_value, run_dir):
    value = output_config.get(key, default_value)

    return resolve_path(value, root_dir=run_dir)


def _get_zip_path(output_config, run_dir):
    zip_path = output_config.get("zip_path")

    if zip_path is not None:
        return resolve_path(zip_path)

    zip_name = output_config.get("zip_name", DEFAULT_ZIP_NAME)
    parent_dir = str(Path(run_dir).parent)

    return str(Path(parent_dir) / zip_name)


def prepare_output_dirs(paths):
    dir_keys = (
        "run_dir",
        "checkpoints_dir",
        "curves_dir",
        "threshold_dir",
        "independent_dir",
        "predictions_dir",
    )

    for key in dir_keys:
        ensure_dir(paths[key])

    file_keys = (
        "raw_log",
        "metrics_csv",
        "config_used",
        "last_checkpoint",
        "best_checkpoint",
        "threshold_results",
        "threshold_plot",
    )

    for key in file_keys:
        output_dir = os.path.dirname(paths[key])

        if output_dir:
            ensure_dir(output_dir)


# **************************************************************************** #
#                                                                              #
#                                  JSON                                        #
#                                                                              #
# **************************************************************************** #


def save_json(data, output_path):
    output_dir = os.path.dirname(output_path)

    if output_dir:
        ensure_dir(output_dir)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data


# **************************************************************************** #
#                                                                              #
#                                   CSV                                        #
#                                                                              #
# **************************************************************************** #


def save_csv(rows, output_path, fieldnames=None):
    output_dir = os.path.dirname(output_path)

    if output_dir:
        ensure_dir(output_dir)

    if fieldnames is None:
        fieldnames = _infer_fieldnames(rows)

    with open(output_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def append_csv_row(row, output_path, fieldnames=None):
    output_dir = os.path.dirname(output_path)

    if output_dir:
        ensure_dir(output_dir)

    if fieldnames is None:
        fieldnames = list(row.keys())

    file_exists = os.path.exists(output_path)

    with open(output_path, "a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def _infer_fieldnames(rows):
    if rows:
        return list(rows[0].keys())

    raise ValueError("Cannot infer CSV fieldnames from empty rows.")


# **************************************************************************** #
#                                                                              #
#                                   Text                                       #
#                                                                              #
# **************************************************************************** #


def append_text(text, output_path, end=""):
    output_dir = os.path.dirname(output_path)

    if output_dir:
        ensure_dir(output_dir)

    with open(output_path, "a", encoding="utf-8") as file:
        file.write(text + end)


def write_text(text, output_path):
    output_dir = os.path.dirname(output_path)

    if output_dir:
        ensure_dir(output_dir)

    with open(output_path, "w", encoding="utf-8") as file:
        file.write(text)


# **************************************************************************** #
#                                                                              #
#                               Checkpoints                                    #
#                                                                              #
# **************************************************************************** #


def get_epoch_checkpoint_path(checkpoint_dir, epoch):
    filename = f"epoch_{epoch}.pth"

    return os.path.join(checkpoint_dir, filename)


# **************************************************************************** #
#                                                                              #
#                                Archives                                      #
#                                                                              #
# **************************************************************************** #


def zip_run_dir(run_dir, zip_path):
    run_dir = str(Path(run_dir))
    zip_path = str(Path(zip_path))

    if zip_path.endswith(".zip"):
        zip_base = zip_path[:-4]
    else:
        zip_base = zip_path

    archive_path = shutil.make_archive(
        base_name=zip_base,
        format="zip",
        root_dir=run_dir,
    )

    return archive_path


def finalize_run(paths):
    if not paths.get("zip_results", False):
        return None

    archive_path = zip_run_dir(
        run_dir=paths["run_dir"],
        zip_path=paths["zip_path"],
    )

    return archive_path
