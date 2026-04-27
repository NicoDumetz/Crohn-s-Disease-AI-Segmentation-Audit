# =============================================================
#
# ██╗  ██╗███████╗██╗  ██╗██╗ █████╗
# ██║  ██║██╔════╝██║ ██╔╝██║██╔══██╗
# ███████║█████╗  █████╔╝ ██║███████║
# ██╔══██║██╔══╝  ██╔═██╗ ██║██╔══██║
# ██║  ██║███████╗██║  ██╗██║██║  ██║
# ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝
#
# File        : config.py
# Project     : Crohn-s-Disease-AI-Segmentation-Audit
# Author      : Nicolas Dumetz
#
# Created     : Monday April 27 2026
#
# =============================================================

import os
import shutil
import yaml

# **************************************************************************** #
#                                                                              #
#                                  Config                                      #
#                                                                              #
# **************************************************************************** #


def load_config(config_path):
    config_path = os.path.abspath(config_path)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if config is None:
        config = {}
    return config


def save_config(config, output_path):
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)


def copy_config(config_path, output_dir, filename="config_used.yaml"):
    config_path = os.path.abspath(config_path)
    output_dir = os.path.abspath(output_dir)
    output_path = os.path.join(output_dir, filename)
    os.makedirs(output_dir, exist_ok=True)
    shutil.copy2(config_path, output_path)
    return output_path


# **************************************************************************** #
#                                                                              #
#                              Config Accessors                                #
#                                                                              #
# **************************************************************************** #


def get_value(config, key, default=None, required=False):
    value = config.get(key, default)
    if required and value is None:
        raise KeyError(f"Missing required config key: {key}")
    return value


def get_nested_value(config, keys, default=None, required=False):
    value = config
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            if required:
                path = ".".join(keys)
                raise KeyError(f"Missing required config key: {path}")
            return default
        value = value[key]
    return value


# **************************************************************************** #
#                                                                              #
#                                   Paths                                      #
#                                                                              #
# **************************************************************************** #


def resolve_path(path, root_dir=None):
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    if root_dir is None:
        root_dir = os.getcwd()
    return os.path.abspath(os.path.join(root_dir, path))
