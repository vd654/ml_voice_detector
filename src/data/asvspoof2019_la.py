"""
Dataset-Adapter für ASVspoof 2019 LA (Logical Access).

Erwartete Struktur (vereinfacht):

- root/
  - ASVspoof2019_LA_train/
    - wav/
    - protocol.txt
  - ASVspoof2019_LA_dev/
  - ASVspoof2019_LA_eval/

Die Protokolldateien enthalten u.a.:
<utt_id> <speaker_id> <system_id> <attack_id> <label>
wobei label in {bonafide, spoof} liegt.
"""

from pathlib import Path
from typing import List

from .base_dataset import AudioSample, BaseAudioDataset
from .preprocessing import AudioPreprocessingConfig


SPLIT_DIR_MAP = {
    "train": "ASVspoof2019_LA_train",
    "dev": "ASVspoof2019_LA_dev",
    "eval": "ASVspoof2019_LA_eval",
}


def _parse_protocol_file(protocol_path: Path, wav_dir: Path) -> List[AudioSample]:
    samples: List[AudioSample] = []
    with protocol_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            utt_id, speaker_id, system_id, attack_id, label_str = parts[:5]
            label = 0 if label_str.lower() == "bonafide" else 1
            wav_path = wav_dir / f"{utt_id}.wav"
            if not wav_path.exists():
                # Datensätze sind groß; wir ignorieren fehlende Dateien still.
                continue
            samples.append(
                AudioSample(
                    path=str(wav_path),
                    label=label,
                    speaker_id=speaker_id,
                    dataset_name="asvspoof2019_la",
                )
            )
    return samples


class ASVspoof2019LADataset(BaseAudioDataset):
    def __init__(
        self,
        root: str,
        split: str,
        preprocessing_cfg: AudioPreprocessingConfig,
    ) -> None:
        root_path = Path(root)
        assert split in SPLIT_DIR_MAP, f"Unbekannter Split: {split}"
        split_dir = root_path / SPLIT_DIR_MAP[split]

        protocol_files = list(split_dir.glob("*.txt"))
        if not protocol_files:
            raise FileNotFoundError(
                f"Keine Protokolldatei in {split_dir} gefunden. "
                "Bitte prüfe die ASVspoof-Struktur."
            )
        protocol_path = protocol_files[0]
        wav_dir = split_dir / "wav"

        samples = _parse_protocol_file(protocol_path, wav_dir)
        super().__init__(
            samples=samples,
            preprocessing_cfg=preprocessing_cfg,
            dataset_name="asvspoof2019_la",
        )


