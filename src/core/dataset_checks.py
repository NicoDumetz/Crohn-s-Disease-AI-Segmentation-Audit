# =============================================================
#
# ██╗  ██╗███████╗██╗  ██╗██╗ █████╗
# ██║  ██║██╔════╝██║ ██╔╝██║██╔══██╗
# ███████║█████╗  █████╔╝ ██║███████║
# ██╔══██║██╔══╝  ██╔═██╗ ██║██╔══██║
# ██║  ██║███████╗██║  ██╗██║██║  ██║
# ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝
#
# File        : dataset_checks.py
# Project     : Crohn-s-Disease-AI-Segmentation-Audit
# Author      : Nicolas Dumetz
#
# Created     : Monday April 27 2026
#
# =============================================================
import os
from collections import Counter
import cv2
from src.core.constants import (
    IMAGE_DIRNAME,
    IMAGE_EXTENSION,
    MASK_DIRNAME,
    MASK_EXTENSION,
    NEGATIVE_IMAGE_PREFIXES,
    POSITIVE_IMAGE_PREFIXES,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
    TEST_SPLIT,
)


# **************************************************************************** #
#                                                                              #
#                             Dataset Checks                                   #
#                                                                              #
# **************************************************************************** #


def check_dataset(
    root_dir,
    splits=(TRAIN_SPLIT, VALIDATION_SPLIT, TEST_SPLIT),
    image_extension=IMAGE_EXTENSION,
    mask_extension=MASK_EXTENSION,
    image_dirname=IMAGE_DIRNAME,
    mask_dirname=MASK_DIRNAME,
    positive_prefixes=POSITIVE_IMAGE_PREFIXES,
    negative_prefixes=NEGATIVE_IMAGE_PREFIXES,
    read_images=True,
):
    report = {
        "root_dir": os.path.abspath(root_dir),
        "splits": {},
        "summary": {
            "images": 0,
            "masks": 0,
            "missing_masks": 0,
            "orphan_masks": 0,
            "unreadable_images": 0,
            "unreadable_masks": 0,
            "empty_masks": 0,
            "shape_mismatches": 0,
            "unknown_labels": 0,
        },
        "ok": True,
    }

    for split in splits:
        split_report = check_split(
            root_dir=root_dir,
            split=split,
            image_extension=image_extension,
            mask_extension=mask_extension,
            image_dirname=image_dirname,
            mask_dirname=mask_dirname,
            positive_prefixes=positive_prefixes,
            negative_prefixes=negative_prefixes,
            read_images=read_images,
        )
        report["splits"][split] = split_report
        _merge_summary(report["summary"], split_report["summary"])

    report["ok"] = _is_report_ok(report)
    return report


# **************************************************************************** #
#                                                                              #
#                              Split Checks                                    #
#                                                                              #
# **************************************************************************** #


def check_split(
    root_dir,
    split,
    image_extension=IMAGE_EXTENSION,
    mask_extension=MASK_EXTENSION,
    image_dirname=IMAGE_DIRNAME,
    mask_dirname=MASK_DIRNAME,
    positive_prefixes=POSITIVE_IMAGE_PREFIXES,
    negative_prefixes=NEGATIVE_IMAGE_PREFIXES,
    read_images=True,
):
    image_dir = os.path.join(root_dir, split, image_dirname)
    mask_dir = os.path.join(root_dir, split, mask_dirname)
    image_names = _list_stems(image_dir, image_extension)
    mask_names = _list_stems(mask_dir, mask_extension)
    image_set = set(image_names)
    mask_set = set(mask_names)

    missing_masks = sorted(image_set - mask_set)
    orphan_masks = sorted(mask_set - image_set)

    details = {
        "missing_masks": missing_masks,
        "orphan_masks": orphan_masks,
        "unreadable_images": [],
        "unreadable_masks": [],
        "empty_masks": [],
        "shape_mismatches": [],
        "unknown_labels": [],
    }
    label_counts = Counter()
    image_shapes = Counter()
    mask_shapes = Counter()

    for name in image_names:
        label = infer_label(name, positive_prefixes, negative_prefixes)
        label_counts[label] += 1

        if label == "unknown":
            details["unknown_labels"].append(name)

        if not read_images:
            continue

        image_path = os.path.join(image_dir, f"{name}{image_extension}")
        mask_path = os.path.join(mask_dir, f"{name}{mask_extension}")
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

        if image is None:
            details["unreadable_images"].append(name)
            continue

        image_shape = _spatial_shape(image)
        image_shapes[str(image_shape)] += 1

        if name not in mask_set:
            continue

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            details["unreadable_masks"].append(name)
            continue

        mask_shape = _spatial_shape(mask)
        mask_shapes[str(mask_shape)] += 1

        if image_shape != mask_shape:
            details["shape_mismatches"].append(
                {
                    "name": name,
                    "image_shape": image_shape,
                    "mask_shape": mask_shape,
                }
            )

        if int(mask.max()) == 0:
            details["empty_masks"].append(name)

    summary = {
        "images": len(image_names),
        "masks": len(mask_names),
        "missing_masks": len(missing_masks),
        "orphan_masks": len(orphan_masks),
        "unreadable_images": len(details["unreadable_images"]),
        "unreadable_masks": len(details["unreadable_masks"]),
        "empty_masks": len(details["empty_masks"]),
        "shape_mismatches": len(details["shape_mismatches"]),
        "unknown_labels": len(details["unknown_labels"]),
    }

    return {
        "split": split,
        "image_dir": os.path.abspath(image_dir),
        "mask_dir": os.path.abspath(mask_dir),
        "summary": summary,
        "labels": dict(label_counts),
        "image_shapes": dict(image_shapes),
        "mask_shapes": dict(mask_shapes),
        "details": details,
        "ok": _is_split_ok(summary),
    }


# **************************************************************************** #
#                                                                              #
#                                  Labels                                      #
#                                                                              #
# **************************************************************************** #


def infer_label(
    name,
    positive_prefixes=POSITIVE_IMAGE_PREFIXES,
    negative_prefixes=NEGATIVE_IMAGE_PREFIXES,
):
    normalized_name = name.lower()
    positive_prefixes = tuple(prefix.lower() for prefix in positive_prefixes)
    negative_prefixes = tuple(prefix.lower() for prefix in negative_prefixes)

    if normalized_name.startswith(positive_prefixes):
        return "positive"
    if normalized_name.startswith(negative_prefixes):
        return "negative"
    return "unknown"


# **************************************************************************** #
#                                                                              #
#                                Formatting                                    #
#                                                                              #
# **************************************************************************** #


def format_dataset_report(report):
    lines = [
        f"Dataset: {report['root_dir']}",
        f"Status: {'OK' if report['ok'] else 'ISSUES FOUND'}",
        "",
    ]

    for split, split_report in report["splits"].items():
        summary = split_report["summary"]
        labels = split_report["labels"]
        lines.extend(
            [
                f"[{split}]",
                f"  images={summary['images']} masks={summary['masks']}",
                f"  labels={labels}",
                (
                    "  issues="
                    f"missing_masks:{summary['missing_masks']}, "
                    f"orphan_masks:{summary['orphan_masks']}, "
                    f"unreadable_images:{summary['unreadable_images']}, "
                    f"unreadable_masks:{summary['unreadable_masks']}, "
                    f"empty_masks:{summary['empty_masks']}, "
                    f"shape_mismatches:{summary['shape_mismatches']}, "
                    f"unknown_labels:{summary['unknown_labels']}"
                ),
                "",
            ]
        )

    return "\n".join(lines).rstrip()


# **************************************************************************** #
#                                                                              #
#                              Internal Helpers                                #
#                                                                              #
# **************************************************************************** #


def _list_stems(directory, extension):
    if not os.path.isdir(directory):
        return []

    names = []
    for filename in os.listdir(directory):
        if filename.endswith(extension):
            names.append(os.path.splitext(filename)[0])

    return sorted(names)


def _spatial_shape(array):
    return tuple(int(value) for value in array.shape[:2])


def _merge_summary(total, split_summary):
    for key, value in split_summary.items():
        total[key] += value


def _is_report_ok(report):
    return all(split_report["ok"] for split_report in report["splits"].values())


def _is_split_ok(summary):
    issue_keys = (
        "missing_masks",
        "orphan_masks",
        "unreadable_images",
        "unreadable_masks",
        "shape_mismatches",
        "unknown_labels",
    )
    return summary["images"] > 0 and all(summary[key] == 0 for key in issue_keys)
