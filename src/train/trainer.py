import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast

from ..data.datamodule import build_dataloaders
from ..features.audio_features import FeatureConfig, LogMelExtractor
from ..models.cnn_crnn import CNNCRNN, ModelConfig
from ..utils.logging import create_summary_writer, get_run_dir
from ..utils.metrics import compute_classification_metrics, confusion_matrix
from ..utils.seed import set_global_seed
from sklearn import metrics as skmetrics


class Trainer:
    def __init__(self, cfg: Dict) -> None:
        self.cfg = cfg
        set_global_seed(cfg.get("seed", 42), deterministic=True)

        self.device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        self.output_dir = Path(cfg["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.train_loader, self.val_loader, self.test_loader = build_dataloaders(cfg)

        feat_cfg = FeatureConfig(sample_rate=cfg["data"]["sample_rate"], **cfg["features"])
        self.feature_extractor = LogMelExtractor(feat_cfg).to(self.device)
        in_channels = 1 + (feat_cfg.n_mfcc if feat_cfg.use_mfcc else 0)

        model_cfg = ModelConfig(
            type=cfg["model"].get("type", "cnn"),
            cnn_channels=cfg["model"].get("cnn_channels"),
            cnn_kernel_sizes=cfg["model"].get("cnn_kernel_sizes"),
            cnn_pools=cfg["model"].get("cnn_pools"),
            rnn_hidden_size=cfg["model"].get("rnn_hidden_size", 128),
            rnn_num_layers=cfg["model"].get("rnn_num_layers", 1),
            dropout=cfg["model"].get("dropout", 0.3),
            spec_augment=cfg["model"].get("spec_augment", False),
            spec_augment_freq_mask=cfg["model"].get("spec_augment_freq_mask", 8),
            spec_augment_time_mask=cfg["model"].get("spec_augment_time_mask", 10),
            output_dim=1 if cfg["train"].get("loss_fn", "bce") == "bce" else 2,
        )
        self.model = CNNCRNN(model_cfg, in_channels=in_channels).to(self.device)

        loss_fn = cfg["train"].get("loss_fn", "bce")
        if loss_fn == "bce":
            self.criterion = nn.BCEWithLogitsLoss()
        elif loss_fn == "ce":
            self.criterion = nn.CrossEntropyLoss()
        else:
            raise ValueError("loss_fn muss 'bce' oder 'ce' sein.")

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=cfg["train"]["learning_rate"],
            weight_decay=cfg["train"].get("weight_decay", 0.0),
        )
        self.scheduler = self._build_scheduler()
        self.scaler = GradScaler(enabled=bool(cfg["train"].get("mixed_precision", False)))

        run_dir = get_run_dir(Path(cfg["logging"]["tensorboard_dir"]))
        self.writer = create_summary_writer(run_dir)

        self.best_metric = float("-inf")
        self.patience = int(cfg["train"].get("early_stop_patience", 5))
        self.no_improve_epochs = 0

    def _build_scheduler(self):
        sched = self.cfg["train"].get("scheduler", "none")
        if sched == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.cfg["train"]["num_epochs"]
            )
        if sched == "step":
            return optim.lr_scheduler.StepLR(
                self.optimizer, step_size=self.cfg["train"].get("step_size", 5), gamma=0.5
            )
        return None

    def _compute_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if isinstance(self.criterion, nn.BCEWithLogitsLoss):
            labels = labels.float()
            return self.criterion(logits, labels)
        return self.criterion(logits, labels.long())

    def _step_batch(self, batch, train: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        audio, labels, dataset_names = batch
        audio = audio.to(self.device)
        labels = torch.as_tensor(labels, device=self.device)

        feats = self.feature_extractor(audio)  # [B, C, F, T]

        if train:
            self.optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=self.scaler.is_enabled()):
                logits = self.model(feats)
                loss = self._compute_loss(logits, labels)
            self.scaler.scale(loss).backward()
            if self.cfg["train"].get("grad_clip_norm", 0) > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg["train"]["grad_clip_norm"]
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scheduler:
                self.scheduler.step()
        else:
            with torch.no_grad():
                logits = self.model(feats)
                loss = self._compute_loss(logits, labels)
        return loss.detach(), logits.detach(), labels.detach()

    def _run_epoch(self, epoch: int, train: bool) -> Dict:
        loader = self.train_loader if train else self.val_loader
        self.model.train(mode=train)

        all_logits = []
        all_labels = []
        total_loss = 0.0
        total_batches = 0

        for batch_idx, batch in enumerate(loader):
            loss, logits, labels = self._step_batch(batch, train=train)
            total_loss += loss.item()
            total_batches += 1

            # logits können Form [B] oder [B,2] haben
            if logits.ndim == 2 and logits.shape[-1] == 2:
                logits_for_metrics = logits[:, 1]  # Wahrscheinlichkeit für Klasse 1
            else:
                logits_for_metrics = logits

            all_logits.append(logits_for_metrics.cpu())
            all_labels.append(labels.cpu())

            if train and (batch_idx + 1) % self.cfg["logging"].get("log_interval", 50) == 0:
                self.writer.add_scalar("train/batch_loss", loss.item(), epoch * len(loader) + batch_idx)

        all_logits = torch.cat(all_logits).numpy()
        all_labels = torch.cat(all_labels).numpy()
        metrics = compute_classification_metrics(all_labels, all_logits)
        metrics["loss"] = total_loss / max(1, total_batches)
        return metrics

    def fit(self) -> Path:
        num_epochs = self.cfg["train"]["num_epochs"]
        best_path = self.output_dir / "best.pt"
        last_path = self.output_dir / "last.pt"

        for epoch in range(1, num_epochs + 1):
            train_metrics = self._run_epoch(epoch, train=True)
            val_metrics = self._run_epoch(epoch, train=False)

            # Logging
            for k, v in train_metrics.items():
                self.writer.add_scalar(f"train/{k}", v, epoch)
            for k, v in val_metrics.items():
                self.writer.add_scalar(f"val/{k}", v, epoch)

            # Early stopping auf Basis val ROC-AUC (robuster als Accuracy)
            val_key = "roc_auc"
            current = val_metrics.get(val_key, float("-inf"))
            if current > self.best_metric:
                self.best_metric = current
                self.no_improve_epochs = 0
                self._save_checkpoint(best_path, epoch, val_metrics)
            else:
                self.no_improve_epochs += 1

            self._save_checkpoint(last_path, epoch, val_metrics)

            if self.no_improve_epochs >= self.patience:
                break

        return best_path

    def _save_checkpoint(self, path: Path, epoch: int, metrics: Dict) -> None:
        ckpt = {
            "model_state_dict": self.model.state_dict(),
            "feature_cfg": self.feature_extractor.cfg.__dict__,
            "model_cfg": self.model.cfg.__dict__,
            "epoch": epoch,
            "metrics": metrics,
            "config": self.cfg,
        }
        torch.save(ckpt, path)

    def test(self, ckpt_path: Path) -> Dict:
        checkpoint = torch.load(ckpt_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        all_logits = []
        all_labels = []
        all_datasets = []
        total_loss = 0.0
        total_batches = 0

        with torch.no_grad():
            for batch in self.test_loader:
                audio, labels, dataset_names = batch
                audio = audio.to(self.device)
                labels = labels.to(self.device)
                feats = self.feature_extractor(audio)
                logits = self.model(feats)
                loss = self._compute_loss(logits, labels)

                if logits.ndim == 2 and logits.shape[-1] == 2:
                    logits_for_metrics = logits[:, 1]
                else:
                    logits_for_metrics = logits

                all_logits.append(logits_for_metrics.cpu())
                all_labels.append(labels.cpu())
                all_datasets.extend(list(dataset_names))
                total_loss += loss.item()
                total_batches += 1

        logits_np = torch.cat(all_logits).numpy()
        labels_np = torch.cat(all_labels).numpy()

        overall = compute_classification_metrics(labels_np, logits_np)
        overall["loss"] = total_loss / max(1, total_batches)
        overall["confusion_matrix"] = confusion_matrix(labels_np, logits_np).tolist()
        try:
            fpr, tpr, _ = skmetrics.roc_curve(labels_np, 1 / (1 + np.exp(-logits_np)))
            overall["roc_curve"] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
            }
        except Exception:
            pass

        per_dataset: Dict[str, Dict] = {}
        if all_datasets:
            import numpy as np

            datasets_arr = np.array(all_datasets)
            for ds_name in np.unique(datasets_arr):
                idx = datasets_arr == ds_name
                per_dataset[ds_name] = compute_classification_metrics(labels_np[idx], logits_np[idx])

        return {"overall": overall, "per_dataset": per_dataset}


