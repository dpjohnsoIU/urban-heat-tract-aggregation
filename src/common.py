"""Shared utilities: config, logging, checkpoint detection."""
import os
import sys
import logging
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    path = path or os.path.join(ROOT, "config", "config.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # resolve paths relative to project root
    for k, v in cfg["paths"].items():
        if k != "gee_export_folder":
            cfg["paths"][k] = os.path.join(ROOT, v)
            os.makedirs(cfg["paths"][k], exist_ok=True)
    return cfg


def get_logger(name, logdir=None):
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if logdir:
        os.makedirs(logdir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(logdir, f"{name}.log"))
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def checkpoint_exists(path):
    """A stage is done if its checkpoint file exists and is non-empty."""
    return os.path.exists(path) and os.path.getsize(path) > 0


def city_slug(cbsa_geoid):
    return f"cbsa_{cbsa_geoid}"
