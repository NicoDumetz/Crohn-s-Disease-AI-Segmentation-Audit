# =============================================================
#
# ██╗  ██╗███████╗██╗  ██╗██╗ █████╗
# ██║  ██║██╔════╝██║ ██╔╝██║██╔══██╗
# ███████║█████╗  █████╔╝ ██║███████║
# ██╔══██║██╔══╝  ██╔═██╗ ██║██╔══██║
# ██║  ██║███████╗██║  ██╗██║██║  ██║
# ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝
#
# File        : constants.py
# Project     : Crohn-s-Disease-AI-Segmentation-Audit
# Author      : Nicolas Dumetz
#
# Created     : Monday April 27 2026
#
# =============================================================

"""Shared constants for the binary segmentation pipeline."""

# **************************************************************************** #
#                                                                              #
#                                  Images                                      #
#                                                                              #
# **************************************************************************** #

# Target square size used by transforms before batching images for the model.
DEFAULT_IMG_SIZE = 512

# Dataset file naming conventions.
IMAGE_EXTENSION = ".jpg"
MASK_EXTENSION = ".png"
IMAGE_DIRNAME = "images"
MASK_DIRNAME = "masks"

# Filename prefixes used to infer image-level labels from the current dataset.
POSITIVE_IMAGE_PREFIXES = ("tp_",)
NEGATIVE_IMAGE_PREFIXES = ("tnp_",)

# Missing masks should fail by default to avoid silently creating false negatives.
ALLOW_MISSING_MASKS = False

# Binary mask threshold after masks are converted to the [0, 1] range.
MASK_BINARIZATION_THRESHOLD = 0.5

# **************************************************************************** #
#                                                                              #
#                                Evaluation                                    #
#                                                                              #
# **************************************************************************** #

# Default probability threshold used to convert model probabilities to binary masks.
DEFAULT_THRESHOLD = 0.5

# Threshold sweep used to find the best binary segmentation operating point.
DEFAULT_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# Small numerical stabilizer used in Dice, IoU, precision, recall, and accuracy.
EPSILON = 1e-7

# **************************************************************************** #
#                                                                              #
#                              Normalization                                   #
#                                                                              #
# **************************************************************************** #

# Supported normalization modes.
NORMALIZATION_IMAGENET = "imagenet"
NORMALIZATION_SIMPLE = "simple"
DEFAULT_NORMALIZATION = NORMALIZATION_IMAGENET

# ImageNet RGB normalization stats used for pretrained RGB encoders.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Simple normalization keeps image values in [0, 1] without channel centering.
SIMPLE_MEAN = (0.0, 0.0, 0.0)
SIMPLE_STD = (1.0, 1.0, 1.0)

# **************************************************************************** #
#                                                                              #
#                              Augmentation                                    #
#                                                                              #
# **************************************************************************** #

# Supported augmentation strengths for training transforms.
AUGMENTATION_LIGHT = "light"
AUGMENTATION_STANDARD = "standard"
AUGMENTATION_STRONG = "strong"
DEFAULT_AUGMENTATION_LEVEL = AUGMENTATION_STANDARD

# Human-readable summary of the transform groups used by the pipeline.
TRANSFORM_FEATURES = {
    "resize": "LongestMaxSize + PadIfNeeded, preserves aspect ratio",
    "geometry": "Affine and moderate HorizontalFlip for probe variation",
    "deformation": "Low-probability ElasticTransform and GridDistortion",
    "noise": "Speckle-like multiplicative noise and mild Gaussian noise",
    "blur": "Light GaussianBlur, MedianBlur, and limited MotionBlur",
    "intensity": "RandomBrightnessContrast, RandomGamma, and CLAHE",
    "normalization": "ImageNet or simple [0,1] normalization",
}

# Standard split name that receives stochastic training augmentations.
TRAIN_SPLIT = "train"
VALIDATION_SPLIT = "val"
TEST_SPLIT = "test"

# **************************************************************************** #
#                                                                              #
#                                  Losses                                      #
#                                                                              #
# **************************************************************************** #

# Default hybrid loss weighting between CE/BCE and Dice.
DEFAULT_CE_WEIGHT = 0.5
DEFAULT_DICE_WEIGHT = 0.5


# **************************************************************************** #
#                                                                              #
#                                  Output                                      #
#                                                                              #
# **************************************************************************** #


DEFAULT_RAW_LOG = "raw.txt"
DEFAULT_METRICS_CSV = "metrics.csv"
DEFAULT_CONFIG_USED = "config_used.yaml"
DEFAULT_CHECKPOINTS_DIR = "checkpoints"
DEFAULT_CURVES_DIR = "curves"
DEFAULT_THRESHOLD_DIR = "threshold_analysis"
DEFAULT_INDEPENDENT_DIR = "independent"
DEFAULT_PREDICTIONS_DIR = "independent/predictions"
DEFAULT_LAST_CHECKPOINT = "checkpoints/last_checkpoint.pth"
DEFAULT_BEST_CHECKPOINT = "checkpoints/best_checkpoint.pth"
DEFAULT_THRESHOLD_RESULTS = "threshold_analysis/threshold_results.json"
DEFAULT_THRESHOLD_PLOT = "threshold_analysis/threshold_metrics.png"
DEFAULT_ZIP_NAME = "run_archive"
