import argparse
from pathlib import Path

from src.train.trainer import Trainer
from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Real-vs-Synthetic Voice Detector")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Pfad zur YAML-Konfiguration.")
    parser.add_argument("--output-dir", type=str, default=None, help="Optionaler Override für Ausgabepfad.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config))
    if args.output_dir:
        cfg["output_dir"] = args.output_dir

    trainer = Trainer(cfg)
    best_ckpt = trainer.fit()
    print(f"Training fertig. Bestes Checkpoint: {best_ckpt}")


if __name__ == "__main__":
    main()


