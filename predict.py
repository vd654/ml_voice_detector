import argparse
from pathlib import Path

from src.inference.predictor import Predictor
from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict real vs synthetic for a single audio file")
    parser.add_argument("--ckpt", type=str, required=True, help="Pfad zum Checkpoint (best.pt).")
    parser.add_argument("--audio", type=str, required=True, help="Pfad zur Audiodatei.")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Pfad zur YAML-Konfiguration.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config))
    predictor = Predictor(Path(args.ckpt), cfg)
    result = predictor.predict_file(Path(args.audio))
    prob = result["prob_synthetic"]
    label = result["label"]
    model_version = result.get("model_version", "unknown")
    print(f"Prob(synthetic)={prob:.4f}, label={label}, model={model_version}")


if __name__ == "__main__":
    main()


