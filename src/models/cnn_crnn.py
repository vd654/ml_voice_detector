from dataclasses import dataclass
from typing import List, Literal, Optional

import torch
import torch.nn as nn
import torchaudio


@dataclass
class ModelConfig:
    type: Literal["cnn", "crnn"] = "cnn"
    cnn_channels: List[int] = None
    cnn_kernel_sizes: List[int] = None
    cnn_pools: List[int] = None
    rnn_hidden_size: int = 128
    rnn_num_layers: int = 1
    dropout: float = 0.3
    spec_augment: bool = False
    spec_augment_freq_mask: int = 8
    spec_augment_time_mask: int = 10
    output_dim: int = 1  # 1 für BCE, 2 für CE

    def __post_init__(self) -> None:
        # einfache Defaults
        if self.cnn_channels is None:
            self.cnn_channels = [32, 64, 128]
        if self.cnn_kernel_sizes is None:
            self.cnn_kernel_sizes = [3, 3, 3]
        if self.cnn_pools is None:
            self.cnn_pools = [2, 2, 2]


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, pool: int) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, pool)),  # Pooling nur über Zeitachse
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNNCRNN(nn.Module):
    """
    Kompakte CNN/CRNN-Baseline für Log-Mel-Features.
    Grundidee: CNN lernt lokale Zeit-Frequenz-Muster, GRU aggregiert zeitlich,
    was gut gegen Verteilungsshifts (neue Speaker/Synthesizer) generalisiert.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        in_channels: int,
    ) -> None:
        super().__init__()
        self.cfg = cfg

        # SpecAugment für Robustheit gegen Overfitting
        if cfg.spec_augment:
            self.specaug_time = torchaudio.transforms.TimeMasking(time_mask_param=cfg.spec_augment_time_mask)
            self.specaug_freq = torchaudio.transforms.FrequencyMasking(freq_mask_param=cfg.spec_augment_freq_mask)
        else:
            self.specaug_time = None
            self.specaug_freq = None

        # CNN-Backbone
        layers = []
        channels = [in_channels] + cfg.cnn_channels
        for i in range(len(cfg.cnn_channels)):
            layers.append(
                ConvBlock(
                    in_ch=channels[i],
                    out_ch=channels[i + 1],
                    kernel_size=cfg.cnn_kernel_sizes[i],
                    pool=cfg.cnn_pools[i],
                )
            )
        self.cnn = nn.Sequential(*layers)

        # Kopfwahl
        if cfg.type == "cnn":
            # global average pooling über Frequenz und Zeit
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.cnn_channels[-1], cfg.output_dim),
            )
        elif cfg.type == "crnn":
            # Frequenzachse mitteln, Zeitachse per GRU aggregieren
            self.rnn = nn.GRU(
                input_size=cfg.cnn_channels[-1],
                hidden_size=cfg.rnn_hidden_size,
                num_layers=cfg.rnn_num_layers,
                batch_first=True,
                bidirectional=True,
            )
            self.head = nn.Sequential(
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.rnn_hidden_size * 2, cfg.output_dim),
            )
        else:
            raise ValueError(f"Unbekannter Modelltyp: {cfg.type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, F, T] Log-Mel-Features
        Gibt Logits zurück: [B, output_dim]
        """
        # SpecAugment nur im Training
        if self.training and self.specaug_freq is not None:
            x = self.specaug_freq(x)
            x = self.specaug_time(x)

        feats = self.cnn(x)  # [B, C, F, T']

        if self.cfg.type == "cnn":
            logits = self.head(feats)  # [B, output_dim]
        else:
            # Mittel über Frequenz, dann Zeitdimension für GRU: [B, T', C]
            feats = feats.mean(dim=2).transpose(1, 2).contiguous()
            rnn_out, _ = self.rnn(feats)
            # letzte Zeitschritt-Repräsentation (oder Mittel)
            pooled = rnn_out.mean(dim=1)
            logits = self.head(pooled)

        if logits.shape[-1] == 1:
            return logits.squeeze(-1)  # [B]
        return logits  # [B, 2]


