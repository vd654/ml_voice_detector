import os
import random
from typing import Optional

import numpy as np
import torch


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    """Setzt Seeds für Python, NumPy und PyTorch für möglichst deterministisches Verhalten."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            # Fallback für ältere PyTorch-Versionen
            pass


def worker_init_fn(worker_id: int) -> None:  # pragma: no cover - DataLoader hook
    """Initialisiert Seeds in DataLoader-Workern."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


