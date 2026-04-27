# =============================================================
#
# ██╗  ██╗███████╗██╗  ██╗██╗ █████╗
# ██║  ██║██╔════╝██║ ██╔╝██║██╔══██╗
# ███████║█████╗  █████╔╝ ██║███████║
# ██╔══██║██╔══╝  ██╔═██╗ ██║██╔══██║
# ██║  ██║███████╗██║  ██╗██║██║  ██║
# ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝
#
# File        : reproducibility.py
# Project     : Crohn-s-Disease-AI-Segmentation-Audit
# Author      : Nicolas Dumetz
#
# Created     : Monday April 27 2026
#
# =============================================================

import os
import random
import numpy as np
import torch

# **************************************************************************** #
#                                                                              #
#                              Reproducibility                                 #
#                                                                              #
# **************************************************************************** #


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32

    np.random.seed(worker_seed)
    random.seed(worker_seed)


# **************************************************************************** #
#                                                                              #
#                                  CuDNN                                       #
#                                                                              #
# **************************************************************************** #


def configure_cudnn(benchmark=True, deterministic=False):
    torch.backends.cudnn.benchmark = benchmark
    torch.backends.cudnn.deterministic = deterministic


def prepare_reproducibility(seed=42, benchmark=True, deterministic=False):
    set_seed(seed)
    configure_cudnn(benchmark=benchmark, deterministic=deterministic)
