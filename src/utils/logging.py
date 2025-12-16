from pathlib import Path
from typing import Optional

from torch.utils.tensorboard import SummaryWriter


def create_summary_writer(log_dir: Path) -> SummaryWriter:
    log_dir.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(log_dir))


def get_run_dir(base_dir: Path, run_name: Optional[str] = None) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    if run_name is None:
        # Einfacher, monotoner Run-Ordner
        idx = 0
        while True:
            candidate = base_dir / f"run_{idx:03d}"
            if not candidate.exists():
                return candidate
            idx += 1
    else:
        run_dir = base_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir


