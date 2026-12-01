"""Loading and preparing the ASCADr (ascad-variable.h5) dataset.

Split used (following Li and Perin, 2024):
  * profiling : first `n_profiling` traces of Profiling_traces (random keys)
  * validation: first `n_val` traces of Attack_traces (fixed key)
  * attack    : next `n_attack` traces of Attack_traces (fixed key, disjoint)

The pipeline keeps raw traces (int8 scale) until `prepare()` is called, so that
Day 2 hiding transformations can be inserted *before* standardization.
"""
from dataclasses import dataclass

import h5py
import numpy as np

from .aes import SBOX, HW


@dataclass
class Split:
    x: np.ndarray            # (N, n_samples) traces
    y: np.ndarray            # (N,) labels for the chosen leakage model
    plaintext: np.ndarray    # (N,) plaintext byte at the target position
    key: np.ndarray          # (N,) key byte at the target position
    masks: np.ndarray | None = None  # (N, 16 or 18) mask bytes, used only for SNR checks


@dataclass
class Dataset:
    profiling: Split
    validation: Split
    attack: Split
    leakage_model: str
    target_byte: int

    @property
    def n_classes(self) -> int:
        return 256 if self.leakage_model == "ID" else 9

    @property
    def n_samples(self) -> int:
        return self.profiling.x.shape[1]


def intermediate(plaintext: np.ndarray, key: np.ndarray) -> np.ndarray:
    """First-round S-box output, the target intermediate value."""
    return SBOX[np.bitwise_xor(plaintext, key)]


def make_labels(plaintext, key, leakage_model: str) -> np.ndarray:
    v = intermediate(plaintext, key)
    if leakage_model == "ID":
        return v.astype(np.int64)
    if leakage_model == "HW":
        return HW[v].astype(np.int64)
    raise ValueError(f"Unknown leakage model: {leakage_model}")


def _read_split(group, start, stop, target_byte, leakage_model, check_labels):
    x = group["traces"][start:stop].astype(np.float32)
    meta = group["metadata"][start:stop]
    pt = meta["plaintext"][:, target_byte].astype(np.uint8)
    key = meta["key"][:, target_byte].astype(np.uint8)
    y = make_labels(pt, key, leakage_model)

    if check_labels and "labels" in group:
        # ASCAD stores Identity labels for byte 2; recomputing them is a cheap
        # guard against reading the wrong byte or a wrong S-box.
        stored = group["labels"][start:stop].astype(np.int64)
        expected = make_labels(pt, key, "ID")
        mismatch = int((stored != expected).sum())
        if mismatch:
            raise ValueError(
                f"{mismatch}/{len(stored)} stored labels differ from S-box(p^k) "
                f"for byte {target_byte}. Check target_byte / dataset file.")
    if len(x) < stop - start:
        raise ValueError(f"Requested {stop - start} traces but only {len(x)} available.")
    names = meta.dtype.names or ()
    masks = meta["masks"].astype(np.uint8) if "masks" in names else None
    return Split(x=x, y=y, plaintext=pt, key=key, masks=masks)


def load_ascadr(path: str, n_profiling: int = 200_000, n_val: int = 5_000,
                n_attack: int = 5_000, target_byte: int = 2,
                leakage_model: str = "ID", check_labels: bool = True) -> Dataset:
    with h5py.File(path, "r") as f:
        prof = _read_split(f["Profiling_traces"], 0, n_profiling,
                           target_byte, leakage_model, check_labels)
        att_group = f["Attack_traces"]
        val = _read_split(att_group, 0, n_val, target_byte, leakage_model, check_labels)
        att = _read_split(att_group, n_val, n_val + n_attack,
                          target_byte, leakage_model, check_labels)

    for name, s in (("validation", val), ("attack", att)):
        if len(np.unique(s.key)) != 1:
            raise ValueError(f"The {name} set must use a single fixed key for guessing entropy.")
    return Dataset(prof, val, att, leakage_model, target_byte)


class Standardizer:
    """Per-sample-point z-score; statistics are fitted on profiling traces only."""

    def fit(self, x: np.ndarray) -> "Standardizer":
        self.mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.std = x.std(axis=0, dtype=np.float64).astype(np.float32)
        self.std[self.std == 0] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)


def prepare(ds: Dataset) -> Dataset:
    """Standardize all splits with profiling statistics (in place, returns ds).

    Used by the Day 1 baseline. Day 2 training keeps the profiling traces raw
    (so augmentation acts on the raw scale) and standardizes per batch; see train.py.
    """
    std = Standardizer().fit(ds.profiling.x)
    for s in (ds.profiling, ds.validation, ds.attack):
        s.x = std.transform(s.x)
    return ds
