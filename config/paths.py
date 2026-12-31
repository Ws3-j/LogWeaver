"""Central project paths, random seed, device and session id.

This module is the single source of truth for filesystem layout and the
global runtime setup. Other modules must import paths from here instead of
recomputing ``PROJECT_ROOT`` or re-seeding generators.
"""
import os
import sys
import math
import time
import random
import hashlib
import datetime

import numpy as np
import torch


def _project_root() -> str:
    """Project root directory.

    Overridable via the ``LOGWEAVER_ROOT`` environment variable; otherwise
    resolved from this file (``config/paths.py`` -> project root).
    """
    return os.environ.get(
        "LOGWEAVER_ROOT",
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )


# ---------------------------------------------------------------------------
# Filesystem layout
# ---------------------------------------------------------------------------
PROJECT_ROOT = _project_root()
DATASET_ROOT = os.path.join(PROJECT_ROOT, "dataset")
CONF_DIR = os.path.join(PROJECT_ROOT, "conf")
LOG_ROOT = os.path.join(PROJECT_ROOT, "logs")
OUTPUT_ROOT = os.path.join(PROJECT_ROOT, "outputs")
PRETRAIN_CACHE = os.path.join(OUTPUT_ROOT, "models", "pretrain")
ROC_DIR = os.path.join(PROJECT_ROOT, "ROC")
CHECKPOINT_ROOT = os.path.join(PROJECT_ROOT, "checkpoints")

GLOVE_PATH = os.path.join(DATASET_ROOT, "glove.6B.300d.txt")


def _ensure_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


for _d in (LOG_ROOT, PRETRAIN_CACHE):
    _ensure_dir(_d)

os.environ.setdefault("TRANSFORMERS_CACHE", PRETRAIN_CACHE)
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = int(os.environ.get("SEED", 6))


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


set_seed(SEED)

#: Device used by training/evaluation.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Session id (timestamp-based, kept for log file names)
# ---------------------------------------------------------------------------
SESSION = "SESSION_" + hashlib.md5(
    time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(time.time() + 8 * 60 * 60)).encode("utf-8")
).hexdigest()


def dataset_dir(name: str) -> str:
    return os.path.join(DATASET_ROOT, name)


def conf_file(name: str) -> str:
    return os.path.join(CONF_DIR, name)
