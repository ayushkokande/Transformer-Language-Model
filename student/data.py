from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch


def load_tokens(path: str | Path, dtype: npt.DTypeLike = np.uint32) -> np.ndarray:
    """
    Memory-map a 1D array of token ids. .npy files keep their own dtype; raw .bin/.dat
    files are read as dtype.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r").ravel()
    if path.suffix in (".bin", ".dat", ""):
        return np.memmap(path, dtype=np.dtype(dtype), mode="r")
    raise ValueError(f"Unsupported dataset format (use .npy or .bin): {path}")


def get_batch(
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample batch_size random windows. Targets are the inputs shifted one token to the left."""
    if len(dataset) <= context_length:
        raise ValueError("Dataset too small for requested context_length")
    starts = np.random.randint(0, len(dataset) - context_length, size=(batch_size,))
    x = np.stack([dataset[i : i + context_length] for i in starts])
    y = np.stack([dataset[i + 1 : i + context_length + 1] for i in starts])
    return (
        torch.tensor(x, dtype=torch.long, device=device),
        torch.tensor(y, dtype=torch.long, device=device),
    )
