from typing import Dict, List, Tuple

from torch.utils.data import DataLoader, Dataset, ConcatDataset

from .asvspoof2019_la import ASVspoof2019LADataset
from .wavefake import WaveFakeDataset
from .preprocessing import AudioPreprocessingConfig
from ..utils.seed import worker_init_fn


def _build_single_dataset(
    name: str, root: str, split: str, preprocessing_cfg: AudioPreprocessingConfig
) -> Dataset:
    if name == "asvspoof2019_la":
        return ASVspoof2019LADataset(root=root, split=split, preprocessing_cfg=preprocessing_cfg)
    if name == "wavefake":
        return WaveFakeDataset(root=root, split=split, preprocessing_cfg=preprocessing_cfg)
    raise ValueError(f"Unbekannter Dataset-Name: {name}")


def _build_concat_dataset(
    cfg_list: List[Dict],
    split: str,
    preprocessing_cfg: AudioPreprocessingConfig,
) -> Dataset:
    datasets: List[Dataset] = []
    for ds_cfg in cfg_list:
        name = ds_cfg["name"]
        root = ds_cfg["root"]
        ds_split = ds_cfg.get("split", split)
        datasets.append(
            _build_single_dataset(
                name=name,
                root=root,
                split=ds_split,
                preprocessing_cfg=preprocessing_cfg,
            )
        )
    if len(datasets) == 1:
        return datasets[0]
    return ConcatDataset(datasets)


def build_dataloaders(
    cfg: Dict,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Erstellt train/val/test DataLoader gemäß der YAML-Konfiguration."""
    data_cfg = cfg["data"]
    prep_cfg = AudioPreprocessingConfig(
        sample_rate=data_cfg["sample_rate"],
        duration_seconds=data_cfg["duration_seconds"],
    )
    num_workers = int(data_cfg.get("num_workers", 4))

    train_ds = _build_concat_dataset(
        cfg_list=data_cfg.get("train_datasets", []),
        split="train",
        preprocessing_cfg=prep_cfg,
    )
    val_ds = _build_concat_dataset(
        cfg_list=data_cfg.get("val_datasets", []),
        split="dev",
        preprocessing_cfg=prep_cfg,
    )
    test_ds = _build_concat_dataset(
        cfg_list=data_cfg.get("test_datasets", []),
        split="eval",
        preprocessing_cfg=prep_cfg,
    )

    batch_size = cfg["train"]["batch_size"]
    eval_batch_size = cfg["eval"]["batch_size"]

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )

    return train_loader, val_loader, test_loader


