"""Общие утилиты: сиды, конфиги, устройство, чекпойнты, CSV-логи."""

from __future__ import annotations

import csv
import logging
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from fontgen.data.charsets import CHARSET_VERSION

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FONTGEN_DATA", PROJECT_ROOT / "data"))
CKPT_ROOT = Path(os.environ.get("FONTGEN_CKPT", PROJECT_ROOT / "checkpoints"))
LOG_ROOT = PROJECT_ROOT / "logs"
FIG_ROOT = PROJECT_ROOT / "reports" / "figures"


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_config(path: str | Path, **overrides: Any) -> dict:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / "configs" / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.update(overrides)
    cfg["_config_path"] = str(path)
    return cfg


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def save_checkpoint(path: str | Path, model: torch.nn.Module, config: dict, *, epoch: int = -1,
                    step: int = -1, optimizer: torch.optim.Optimizer | None = None,
                    extra: dict | None = None, dataset_version: str = "v1") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = {
        "state_dict": model.state_dict(),
        "config": config,
        "charset_version": CHARSET_VERSION,
        "dataset_version": dataset_version,
        "model_class": type(model).__name__,
        "epoch": epoch,
        "step": step,
        "git_commit": git_commit(),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if optimizer is not None:
        obj["optimizer"] = optimizer.state_dict()
    if extra:
        obj.update(extra)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if ckpt.get("charset_version") != CHARSET_VERSION:
        raise ValueError(f"{path}: charset {ckpt.get('charset_version')} != {CHARSET_VERSION}")
    return ckpt


class CSVLogger:
    """Построчный CSV-лог обучения: добавляет колонки по мере появления."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                self.rows = list(csv.DictReader(f))

    def log(self, **row: Any) -> None:
        row.setdefault("time", time.strftime("%H:%M:%S"))
        self.rows.append(row)
        keys: list[str] = []
        for r in self.rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)


def get_logger(name: str, logfile: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if logfile:
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logfile, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger
