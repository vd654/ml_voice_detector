from pathlib import Path
from typing import Dict

import torch

from ..data.preprocessing import AudioPreprocessingConfig, AudioPreprocessor
from ..features.audio_features import FeatureConfig, LogMelExtractor
from ..models.cnn_crnn import CNNCRNN, ModelConfig


class Predictor:
    def __init__(self, ckpt_path: Path, cfg: Dict) -> None:
        self.device = torch.device(cfg.get("device", "cpu"))
        checkpoint = torch.load(ckpt_path, map_location=self.device)

        feat_cfg_dict = checkpoint.get("feature_cfg", cfg.get("features", {}))
        data_cfg = cfg["data"]
        self.prep_cfg = AudioPreprocessingConfig(
            sample_rate=data_cfg["sample_rate"],
            duration_seconds=data_cfg["duration_seconds"],
        )
        self.preprocessor = AudioPreprocessor(self.prep_cfg)

        feat_cfg = FeatureConfig(sample_rate=data_cfg["sample_rate"], **feat_cfg_dict)
        self.feature_extractor = LogMelExtractor(feat_cfg).to(self.device)
        in_channels = 1 + (feat_cfg.n_mfcc if feat_cfg.use_mfcc else 0)

        model_cfg_dict = checkpoint.get("model_cfg", cfg.get("model", {}))
        model_cfg = ModelConfig(**model_cfg_dict)
        self.model = CNNCRNN(model_cfg, in_channels=in_channels).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.model_version = checkpoint.get("config", {}).get("model", {}).get("type", "unknown")

    @torch.no_grad()
    def predict_file(self, audio_path: Path) -> Dict:
        audio = self.preprocessor(str(audio_path))
        audio = audio.unsqueeze(0).to(self.device)
        feats = self.feature_extractor(audio)
        logits = self.model(feats)
        if logits.ndim == 2 and logits.shape[-1] == 2:
            logit = logits[:, 1]
        else:
            logit = logits
        prob = torch.sigmoid(logit).item()
        label = int(prob >= 0.5)
        return {
            "prob_synthetic": prob,
            "label": label,
            "model_version": self.model_version,
        }


