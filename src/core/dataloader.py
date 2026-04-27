# =============================================================
#
# ██╗  ██╗███████╗██╗  ██╗██╗ █████╗
# ██║  ██║██╔════╝██║ ██╔╝██║██╔══██╗
# ███████║█████╗  █████╔╝ ██║███████║
# ██╔══██║██╔══╝  ██╔═██╗ ██║██╔══██║
# ██║  ██║███████╗██║  ██╗██║██║  ██║
# ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝
#
# File        : dataloader.py
# Project     : Crohn-s-Disease-AI-Segmentation-Audit
# Author      : Nicolas Dumetz
#
# Created     : Monday April 27 2026
#
# =============================================================

import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from src.core.constants import (
    ALLOW_MISSING_MASKS,
    DEFAULT_AUGMENTATION_LEVEL,
    DEFAULT_IMG_SIZE,
    DEFAULT_NORMALIZATION,
    IMAGE_DIRNAME,
    IMAGE_EXTENSION,
    MASK_BINARIZATION_THRESHOLD,
    MASK_DIRNAME,
    MASK_EXTENSION,
    NEGATIVE_IMAGE_PREFIXES,
    POSITIVE_IMAGE_PREFIXES,
)
from src.core.transforms import get_transforms
from src.core.reproducibility import seed_worker


# **************************************************************************** #
#                                                                              #
#                                  Dataset                                     #
#                                                                              #
# **************************************************************************** #


class CrohnDataset(Dataset):
    def __init__(
        self,
        root_dir,
        split="train",
        img_size=DEFAULT_IMG_SIZE,
        transform=None,
        image_extension=IMAGE_EXTENSION,
        mask_extension=MASK_EXTENSION,
        image_dirname=IMAGE_DIRNAME,
        mask_dirname=MASK_DIRNAME,
        positive_prefixes=POSITIVE_IMAGE_PREFIXES,
        negative_prefixes=NEGATIVE_IMAGE_PREFIXES,
        allow_missing_masks=ALLOW_MISSING_MASKS,
    ):
        self.root_dir = root_dir
        self.split = split
        self.img_size = img_size
        self.transform = transform
        self.image_extension = image_extension
        self.mask_extension = mask_extension
        self.image_dirname = image_dirname
        self.mask_dirname = mask_dirname
        self.positive_prefixes = tuple(prefix.lower() for prefix in positive_prefixes)
        self.negative_prefixes = tuple(prefix.lower() for prefix in negative_prefixes)
        self.allow_missing_masks = allow_missing_masks

        self.img_dir = os.path.join(root_dir, split, image_dirname)
        self.mask_dir = os.path.join(root_dir, split, mask_dirname)
        self.filenames = self._load_filenames()

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        name = self.filenames[index]
        image = self._load_image(name)
        mask = self._load_mask(name, image)
        label = self._build_label(name)

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]

        mask = self._prepare_mask(mask)

        return image, mask, label, name

    def _load_filenames(self):
        if not os.path.isdir(self.img_dir):
            raise FileNotFoundError(f"Image directory not found: {self.img_dir}")

        files = os.listdir(self.img_dir)
        filenames = []

        for file in files:
            if file.endswith(self.image_extension):
                filenames.append(os.path.splitext(file)[0])

        filenames.sort()

        if len(filenames) == 0:
            raise RuntimeError(f"No images found in: {self.img_dir}")

        return filenames

    def _load_image(self, name):
        image_path = os.path.join(self.img_dir, f"{name}{self.image_extension}")
        image = cv2.imread(image_path)

        if image is None:
            raise FileNotFoundError(f"Image not found or unreadable: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        return image

    def _load_mask(self, name, image):
        mask_path = os.path.join(self.mask_dir, f"{name}{self.mask_extension}")
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask is None and not self.allow_missing_masks:
            raise FileNotFoundError(f"Mask not found or unreadable: {mask_path}")

        if mask is None:
            mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)

        return mask

    def _build_label(self, name):
        normalized_name = name.lower()

        if normalized_name.startswith(self.positive_prefixes):
            label_value = 1.0
        elif normalized_name.startswith(self.negative_prefixes):
            label_value = 0.0
        else:
            raise ValueError(
                f"Cannot infer label for '{name}'. Expected prefixes "
                f"{self.positive_prefixes} or {self.negative_prefixes}."
            )

        label = torch.tensor(label_value, dtype=torch.float32)

        return label

    def _prepare_mask(self, mask):
        if not torch.is_tensor(mask):
            mask = torch.from_numpy(mask)

        mask = mask.float()

        if mask.max() > 1:
            mask = mask / 255.0

        mask = (mask > MASK_BINARIZATION_THRESHOLD).float()

        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        return mask


# **************************************************************************** #
#                                                                              #
#                              Dataset Factory                                 #
#                                                                              #
# **************************************************************************** #


def create_dataset(
    root_dir,
    split,
    img_size,
    normalization=DEFAULT_NORMALIZATION,
    augmentation_level=DEFAULT_AUGMENTATION_LEVEL,
    transform=None,
    positive_prefixes=POSITIVE_IMAGE_PREFIXES,
    negative_prefixes=NEGATIVE_IMAGE_PREFIXES,
    allow_missing_masks=ALLOW_MISSING_MASKS,
):
    if transform is None:
        transform = get_transforms(
            img_size=img_size,
            split=split,
            normalization=normalization,
            augmentation_level=augmentation_level,
        )

    dataset = CrohnDataset(
        root_dir=root_dir,
        split=split,
        img_size=img_size,
        transform=transform,
        positive_prefixes=positive_prefixes,
        negative_prefixes=negative_prefixes,
        allow_missing_masks=allow_missing_masks,
    )

    return dataset


# **************************************************************************** #
#                                                                              #
#                             Dataloader Factory                               #
#                                                                              #
# **************************************************************************** #


def create_dataloader(
    root_dir,
    split,
    img_size,
    batch_size,
    num_workers,
    shuffle=False,
    pin_memory=True,
    normalization=DEFAULT_NORMALIZATION,
    augmentation_level=DEFAULT_AUGMENTATION_LEVEL,
    positive_prefixes=POSITIVE_IMAGE_PREFIXES,
    negative_prefixes=NEGATIVE_IMAGE_PREFIXES,
    allow_missing_masks=ALLOW_MISSING_MASKS,
    seed=None,
    drop_last=False,
):
    dataset = create_dataset(
        root_dir=root_dir,
        split=split,
        img_size=img_size,
        normalization=normalization,
        augmentation_level=augmentation_level,
        positive_prefixes=positive_prefixes,
        negative_prefixes=negative_prefixes,
        allow_missing_masks=allow_missing_masks,
    )

    generator = None

    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=drop_last,
    )

    return loader


# **************************************************************************** #
#                                                                              #
#                                Inspection                                    #
#                                                                              #
# **************************************************************************** #


def inspect_batch(loader):
    images, masks, labels, names = next(iter(loader))

    report = {
        "images_shape": tuple(images.shape),
        "masks_shape": tuple(masks.shape),
        "labels_shape": tuple(labels.shape),
        "first_name": names[0],
        "mask_values": torch.unique(masks).tolist(),
    }

    return report
