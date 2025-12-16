import argparse
import json
from pathlib import Path

from src.train.trainer import Trainer
from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Real-vs-Synthetic Voice Detector")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Pfad zur YAML-Konfiguration.")
    parser.add_argument("--ckpt", type=str, required=True, help="Pfad zum Checkpoint (best.pt).")
    parser.add_argument("--output", type=str, default="results.json", help="Pfad für gespeicherte Ergebnisse.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config))
    trainer = Trainer(cfg)
    results = trainer.test(Path(args.ckpt))
    out_path = Path(args.output)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Evaluation fertig. Ergebnisse gespeichert unter {out_path}")


if __name__ == "__main__":
    main()


