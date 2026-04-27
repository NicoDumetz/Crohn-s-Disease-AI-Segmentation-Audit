# =============================================================
#
# ██╗  ██╗███████╗██╗  ██╗██╗ █████╗
# ██║  ██║██╔════╝██║ ██╔╝██║██╔══██╗
# ███████║█████╗  █████╔╝ ██║███████║
# ██╔══██║██╔══╝  ██╔═██╗ ██║██╔══██║
# ██║  ██║███████╗██║  ██╗██║██║  ██║
# ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝
#
# File        : logger.py
# Project     : Crohn-s-Disease-AI-Segmentation-Audit
# Author      : Nicolas Dumetz
#
# Created     : Monday April 27 2026
#
# =============================================================

import csv
import os

# **************************************************************************** #
#                                                                              #
#                                  Logging                                     #
#                                                                              #
# **************************************************************************** #


class RunLogger:
    def __init__(self, raw_log_path, metrics_csv_path):
        self.raw_log_path = raw_log_path
        self.metrics_csv_path = metrics_csv_path
        raw_log_dir = os.path.dirname(raw_log_path)
        metrics_dir = os.path.dirname(metrics_csv_path)
        os.makedirs(raw_log_dir, exist_ok=True)
        os.makedirs(metrics_dir, exist_ok=True)

    def log(self, message):
        print(message)

        with open(self.raw_log_path, "a", encoding="utf-8") as file:
            file.write(message + "\n")

    def log_epoch_metrics(self, row):
        file_exists = os.path.exists(self.metrics_csv_path)
        with open(self.metrics_csv_path, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=row.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
