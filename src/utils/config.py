import argparse
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(config_path: Path) -> Dict[str, Any]:
    """Lädt eine YAML-Konfigurationsdatei."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_common_args() -> argparse.Namespace:
    """Parst CLI-Argumente, die von train/evaluate/predict gemeinsam genutzt werden."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Pfad zur YAML-Konfiguration.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optionales Ausgabeverzeichnis, überschreibt config.output_dir.",
    )
    return parser.parse_known_args()[0]


def merge_overrides(cfg: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Mische einfache Override-Werte in die Konfiguration."""
    for key, value in overrides.items():
        if value is None:
            continue
        cfg[key] = value
    return cfg


