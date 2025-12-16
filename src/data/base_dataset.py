from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from .preprocessing import AudioPreprocessor, AudioPreprocessingConfig


@dataclass
class AudioSample:
    path: str
    label: int  # 0 = real, 1 = synthetic
    speaker_id: Optional[str] = None
    dataset_name: Optional[str] = None


class BaseAudioDataset(Dataset):
    """Abstrakte Basisklasse: speichert Pfade und Labels, Preprocessing wird injiziert."""

    def __init__(
        self,
        samples: List[AudioSample],
        preprocessing_cfg: AudioPreprocessingConfig,
        dataset_name: str,
    ) -> None:
        self.samples = samples
        self.preprocessor = AudioPreprocessor(preprocessing_cfg)
        self.dataset_name = dataset_name

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        sample = self.samples[idx]
        audio = self.preprocessor(sample.path)
        label = int(sample.label)
        dataset_name = sample.dataset_name or self.dataset_name
        return audio, label, dataset_name


