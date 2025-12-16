"""
Vereinfachter Adapter für WaveFake-ähnliche Datensätze.

Erwartete Struktur:

- root/
  - metadata.csv  (Spalten: path,label,speaker_id optional)
  - audio-Dateien relativ zu root

Label-Konvention:
- label == "real"  -> 0
- label == "fake"  -> 1
oder direkt 0/1 als Integer.
"""

from pathlib import Path
from typing import List

import csv

from .base_dataset import AudioSample, BaseAudioDataset
from .preprocessing import AudioPreprocessingConfig


def _parse_metadata(root: Path, split: str) -> List[AudioSample]:
    # Wir erlauben z.B. metadata_train.csv, metadata_dev.csv, metadata_test.csv
    candidates = [
        root / f"metadata_{split}.csv",
        root / "metadata.csv",
    ]
    meta_path = None
    for c in candidates:
        if c.exists():
            meta_path = c
            break
    if meta_path is None:
        raise FileNotFoundError(
            f"Keine Metadatendatei für Split '{split}' in {root} gefunden."
        )

    samples: List[AudioSample] = []
    with meta_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel_path = row.get("path") or row.get("filepath")
            if not rel_path:
                continue
            full_path = root / rel_path
            if not full_path.exists():
                continue

            label_raw = row.get("label", "")
            if label_raw.lower() in ("real", "bonafide", "human"):
                label = 0
            elif label_raw.lower() in ("fake", "spoof", "synthetic", "ai"):
                label = 1
            else:
                # evtl. numerische Labels
                try:
                    label = int(label_raw)
                except Exception:
                    continue

            speaker_id = row.get("speaker_id") or row.get("speaker")
            samples.append(
                AudioSample(
                    path=str(full_path),
                    label=label,
                    speaker_id=speaker_id,
                    dataset_name="wavefake",
                )
            )
    return samples


class WaveFakeDataset(BaseAudioDataset):
    def __init__(
        self,
        root: str,
        split: str,
        preprocessing_cfg: AudioPreprocessingConfig,
    ) -> None:
        root_path = Path(root)
        samples = _parse_metadata(root_path, split)
        super().__init__(
            samples=samples,
            preprocessing_cfg=preprocessing_cfg,
            dataset_name="wavefake",
        )


