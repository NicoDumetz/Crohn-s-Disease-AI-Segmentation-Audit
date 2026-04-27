# =============================================================
#
# ██╗  ██╗███████╗██╗  ██╗██╗ █████╗
# ██║  ██║██╔════╝██║ ██╔╝██║██╔══██╗
# ███████║█████╗  █████╔╝ ██║███████║
# ██╔══██║██╔══╝  ██╔═██╗ ██║██╔══██║
# ██║  ██║███████╗██║  ██╗██║██║  ██║
# ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝
#
# File        : transforms.py
# Project     : Crohn-s-Disease-AI-Segmentation-Audit
# Author      : Nicolas Dumetz
#
# Created     : Monday April 27 2026
#
# =============================================================

import cv2
import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2

from src.core.constants import (
    AUGMENTATION_LIGHT,
    AUGMENTATION_STANDARD,
    AUGMENTATION_STRONG,
    DEFAULT_AUGMENTATION_LEVEL,
    DEFAULT_NORMALIZATION,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NORMALIZATION_IMAGENET,
    NORMALIZATION_SIMPLE,
    SIMPLE_MEAN,
    SIMPLE_STD,
    TRAIN_SPLIT,
    TRANSFORM_FEATURES,
)


# **************************************************************************** #
#                                                                              #
#                              Augmentations                                   #
#                                                                              #
# **************************************************************************** #


def add_speckle_noise(image, std_range=(0.03, 0.10), **kwargs):
    image = image.astype(np.float32)
    std = np.random.uniform(std_range[0], std_range[1])
    noise = np.random.normal(loc=0.0, scale=std, size=image.shape)
    image = image + image * noise

    return np.clip(image, 0, 255).astype(np.uint8)


# **************************************************************************** #
#                                                                              #
#                              Normalization                                   #
#                                                                              #
# **************************************************************************** #


def get_normalization_stats(normalization=DEFAULT_NORMALIZATION):
    if normalization == NORMALIZATION_IMAGENET:
        return IMAGENET_MEAN, IMAGENET_STD
    if normalization == NORMALIZATION_SIMPLE:
        return SIMPLE_MEAN, SIMPLE_STD
    raise ValueError(f"Unknown normalization mode: {normalization}")


# **************************************************************************** #
#                                                                              #
#                            Transform Factory                                 #
#                                                                              #
# **************************************************************************** #


def get_transforms(
    img_size,
    split=TRAIN_SPLIT,
    normalization=DEFAULT_NORMALIZATION,
    augmentation_level=DEFAULT_AUGMENTATION_LEVEL,
):
    mean, std = get_normalization_stats(normalization)

    if split == TRAIN_SPLIT:
        return get_train_transforms(img_size, mean, std, augmentation_level)

    return get_eval_transforms(img_size, mean, std)


# **************************************************************************** #
#                                                                              #
#                             Train Transforms                                 #
#                                                                              #
# **************************************************************************** #


def get_train_transforms(img_size, mean, std, augmentation_level=DEFAULT_AUGMENTATION_LEVEL):
    transforms = [
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(
            min_height=img_size,
            min_width=img_size,
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            mask_value=0,
        ),
    ]

    if augmentation_level in (AUGMENTATION_LIGHT, AUGMENTATION_STANDARD, AUGMENTATION_STRONG):
        transforms.extend(
            [
                A.HorizontalFlip(p=0.30),
                A.Affine(
                    scale=(0.95, 1.08),
                    translate_percent=(-0.03, 0.03),
                    rotate=(-12, 12),
                    shear=(-3, 3),
                    mode=cv2.BORDER_CONSTANT,
                    cval=0,
                    cval_mask=0,
                    p=0.45,
                ),
            ]
        )

    if augmentation_level in (AUGMENTATION_STANDARD, AUGMENTATION_STRONG):
        transforms.extend(
            [
                A.OneOf(
                    [
                        A.RandomBrightnessContrast(
                            brightness_limit=0.15,
                            contrast_limit=0.20,
                            p=1.0,
                        ),
                        A.RandomGamma(gamma_limit=(80, 120), p=1.0),
                        A.CLAHE(clip_limit=(1.0, 3.0), tile_grid_size=(8, 8), p=1.0),
                    ],
                    p=0.50,
                ),
                A.OneOf(
                    [
                        A.Lambda(image=add_speckle_noise, p=1.0),
                        A.GaussNoise(var_limit=(6.5, 162.5), p=1.0),
                    ],
                    p=0.35,
                ),
                A.OneOf(
                    [
                        A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                        A.MedianBlur(blur_limit=3, p=1.0),
                    ],
                    p=0.20,
                ),
                A.OneOf(
                    [
                        A.ElasticTransform(
                            alpha=10,
                            sigma=4,
                            alpha_affine=4,
                            border_mode=cv2.BORDER_CONSTANT,
                            value=0,
                            mask_value=0,
                            p=1.0,
                        ),
                        A.GridDistortion(
                            num_steps=5,
                            distort_limit=0.05,
                            border_mode=cv2.BORDER_CONSTANT,
                            value=0,
                            mask_value=0,
                            p=1.0,
                        ),
                    ],
                    p=0.15,
                ),
            ]
        )

    if augmentation_level == AUGMENTATION_STRONG:
        transforms.extend(
            [
                A.Affine(
                    scale=(0.92, 1.12),
                    translate_percent=(-0.04, 0.04),
                    rotate=(-18, 18),
                    shear=(-5, 5),
                    mode=cv2.BORDER_CONSTANT,
                    cval=0,
                    cval_mask=0,
                    p=0.25,
                ),
                A.CoarseDropout(
                    max_holes=2,
                    max_height=int(img_size * 0.05),
                    max_width=int(img_size * 0.05),
                    min_holes=1,
                    min_height=int(img_size * 0.02),
                    min_width=int(img_size * 0.02),
                    fill_value=0,
                    mask_fill_value=0,
                    p=0.05,
                ),
                A.ImageCompression(
                    quality_lower=75,
                    quality_upper=100,
                    p=0.10,
                ),
                A.MotionBlur(
                    blur_limit=3,
                    p=0.05,
                ),
            ]
        )

    transforms.extend(
        [
            A.Normalize(mean=mean, std=std, max_pixel_value=255.0),
            ToTensorV2(),
        ]
    )

    return A.Compose(transforms)


# **************************************************************************** #
#                                                                              #
#                              Eval Transforms                                 #
#                                                                              #
# **************************************************************************** #


def get_eval_transforms(img_size, mean, std):
    transforms = [
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(
            min_height=img_size,
            min_width=img_size,
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            mask_value=0,
        ),
        A.Normalize(mean=mean, std=std, max_pixel_value=255.0),
        ToTensorV2(),
    ]

    return A.Compose(transforms)
