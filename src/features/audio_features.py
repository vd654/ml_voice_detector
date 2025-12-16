from dataclasses import dataclass
from typing import Optional

import torch
import torchaudio


@dataclass
class FeatureConfig:
    sample_rate: int
    n_mels: int = 64
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    f_min: float = 20.0
    f_max: Optional[float] = 7600.0
    use_mfcc: bool = False
    n_mfcc: int = 20


class LogMelExtractor(torch.nn.Module):
    def __init__(self, cfg: FeatureConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            n_mels=cfg.n_mels,
        )
        self.to_db = torchaudio.transforms.AmplitudeToDB(stype="power")
        if cfg.use_mfcc:
            self.mfcc = torchaudio.transforms.MFCC(
                sample_rate=cfg.sample_rate,
                n_mfcc=cfg.n_mfcc,
                melkwargs=dict(
                    n_fft=cfg.n_fft,
                    hop_length=cfg.hop_length,
                    f_min=cfg.f_min,
                    f_max=cfg.f_max,
                    n_mels=cfg.n_mels,
                ),
            )
        else:
            self.mfcc = None

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Erwartet Audio als Tensor [B, T] oder [T].
        Gibt Features als [B, C, F, T'] zurück.
        """
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)

        mel = self.mel(audio)
        mel_db = self.to_db(mel)  # [B, n_mels, T]
        feats = mel_db.unsqueeze(1)  # [B, 1, n_mels, T]

        if self.mfcc is not None:
            mfcc = self.mfcc(audio)  # [B, n_mfcc, T]
            mfcc = mfcc.unsqueeze(1)
            feats = torch.cat([feats, mfcc], dim=1)  # Kanalstapelung

        return feats


