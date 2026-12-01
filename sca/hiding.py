"""Software emulation of hiding countermeasures on measured traces.

These transformations model properties of the *target device*, so they are
applied once to every split (profiling, validation and attack) with a fixed
hiding seed that is independent of the training seed. All parameters are in
the raw trace scale (int8 units), before standardization, following Li and
Perin (2024, Sect. 4.1).

Desynchronization: each trace is delayed by s samples, s ~ N(delta/2, delta/6)
rounded and clipped to [0, delta]. The paper gives the mean (delta/2) and plots
the distribution (Fig. 1); the standard deviation delta/6 (the range covers
+-3 sigma) is our reading of that figure and is documented as an assumption.
Shifting is circular (np.roll): the trimmed ASCADr window holds no points of
interest in its last 200 samples, so wrapped samples carry no leakage.

Gaussian noise: additive N(0, sigma^2) per sample point, independent per trace.
"""
import numpy as np

from .data import Dataset


def desync_shifts(n: int, delta: int, rng: np.random.Generator) -> np.ndarray:
    if delta <= 0:
        return np.zeros(n, dtype=np.int64)
    s = rng.normal(delta / 2, delta / 6, size=n)
    return np.clip(np.rint(s), 0, delta).astype(np.int64)


def roll_rows(x: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Circularly shift each row of x to the right by its own shift."""
    n, length = x.shape
    idx = (np.arange(length)[None, :] - shifts[:, None]) % length
    return np.take_along_axis(x, idx, axis=1)


CHUNK = 10_000   # rows per chunk, keeps temporary arrays small on 200k x 1400 traces


def apply_desync(x: np.ndarray, delta: int, rng: np.random.Generator) -> np.ndarray:
    if delta <= 0:
        return x
    shifts = desync_shifts(len(x), delta, rng)
    out = np.empty_like(x)
    for i in range(0, len(x), CHUNK):
        out[i:i + CHUNK] = roll_rows(x[i:i + CHUNK], shifts[i:i + CHUNK])
    return out


def apply_noise(x: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    if sigma <= 0:
        return x
    out = x.astype(np.float32, copy=True)
    for i in range(0, len(x), CHUNK):
        block = out[i:i + CHUNK]
        block += rng.normal(0.0, sigma, size=block.shape).astype(np.float32)
    return out


def apply_hiding(ds: Dataset, delta: int = 0, sigma: float = 0.0, seed: int = 12345) -> Dataset:
    """Apply desync then noise to every split, in place. Returns ds."""
    if delta <= 0 and sigma <= 0:
        return ds
    for offset, split in enumerate((ds.profiling, ds.validation, ds.attack)):
        rng = np.random.default_rng(seed + offset)       # independent stream per split
        split.x = apply_noise(apply_desync(split.x, delta, rng), sigma, rng)
    return ds
