"""Configuration loading shared by train.py and eval.py."""

import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "config.yaml"


def load_config(path=CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["dataset"]["root"] = os.environ.get("LIBRISPEECH_ROOT", cfg["dataset"].get("root", "q1/data"))
    return cfg
