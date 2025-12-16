from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torchaudio


@dataclass
class AudioPreprocessingConfig:
    sample_rate: int = 16000
    duration_seconds: float = 4.0
    silence_threshold: float = 1e-4


class AudioPreprocessor:
    """Resampling, Normalisierung, optionales Silence-Trimming und Fixlängen-Padding."""

    def __init__(self, cfg: AudioPreprocessingConfig) -> None:
        self.cfg = cfg
        self.target_num_samples = int(cfg.sample_rate * cfg.duration_seconds)

    def load(self, path: str) -> torch.Tensor:
        wav, sr = torchaudio.load(path)
        if wav.ndim > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != self.cfg.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.cfg.sample_rate)
        return wav.squeeze(0)

    def _trim_silence(self, audio: torch.Tensor) -> torch.Tensor:
        arr = audio.numpy()
        idx = np.where(np.abs(arr) > self.cfg.silence_threshold)[0]
        if idx.size == 0:
            return audio
        start = idx[0]
        end = idx[-1] + 1
        return audio[start:end]

    def _normalize(self, audio: torch.Tensor) -> torch.Tensor:
        max_val = audio.abs().max().item()
        if max_val > 0:
            audio = audio / max_val
        return audio

    def _pad_or_crop(self, audio: torch.Tensor) -> torch.Tensor:
        n = audio.shape[-1]
        if n == self.target_num_samples:
            return audio
        if n > self.target_num_samples:
            return audio[: self.target_num_samples]
        pad_len = self.target_num_samples - n
        return torch.nn.functional.pad(audio, (0, pad_len))

    def __call__(self, path: str) -> torch.Tensor:
        audio = self.load(path)
        audio = self._trim_silence(audio)
        audio = self._normalize(audio)
        audio = self._pad_or_crop(audio)
        return audio


