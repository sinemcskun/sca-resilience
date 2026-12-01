"""Unit tests for hiding emulation, data augmentation and the SNR function."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sca.augment import Augmenter, epoch_indices  # noqa: E402
from sca.data import Standardizer  # noqa: E402
from sca.hiding import apply_desync, apply_noise, desync_shifts, roll_rows  # noqa: E402
from sca.metrics import snr  # noqa: E402


def test_desync_shift_distribution():
    s = desync_shifts(200_000, 100, np.random.default_rng(0))
    assert s.min() >= 0 and s.max() <= 100
    assert abs(s.mean() - 50) < 0.2                 # mean delta/2 (Li and Perin, 2024)
    assert abs(s.std() - 100 / 6) < 0.5              # documented assumption delta/6


def test_desync_moves_a_feature_by_the_drawn_shift():
    x = np.zeros((5, 1400), dtype=np.float32)
    x[:, 1000] = 1.0
    shifts = np.array([0, 3, 50, 99, 100])
    y = roll_rows(x, shifts)
    assert np.array_equal(np.argmax(y, axis=1), 1000 + shifts)


def test_desync_zero_is_identity_and_chunking_is_consistent():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(25_000, 64)).astype(np.float32)      # > one chunk
    assert apply_desync(x, 0, rng) is x
    a = apply_desync(x, 10, np.random.default_rng(7))
    b = roll_rows(x, desync_shifts(len(x), 10, np.random.default_rng(7)))
    assert np.array_equal(a, b)


def test_noise_has_requested_std():
    x = np.zeros((20_000, 100), dtype=np.float32)
    y = apply_noise(x, 3.0, np.random.default_rng(2))
    assert abs(y.std() - 3.0) < 0.02 and abs(y.mean()) < 0.02


def test_shift_augmentation_is_zero_mean_and_bounded():
    torch.manual_seed(0)
    aug = Augmenter("shift", delta_aug=30)
    x = torch.zeros(20_000, 400)
    x[:, 200] = 1.0
    shifts = aug(x).argmax(dim=1) - 200
    assert shifts.min() >= -30 and shifts.max() <= 30
    assert abs(shifts.float().mean().item()) < 0.3
    assert abs(shifts.float().std().item() - 10) < 0.5        # delta_aug / 3


def test_combined_augmentation_shifts_and_adds_noise():
    torch.manual_seed(0)
    x = torch.zeros(2_000, 400)
    x[:, 200] = 100.0
    y = Augmenter("combined", delta_aug=20, sigma_aug=1.0)(x)
    assert (y.argmax(dim=1) - 200).abs().max() <= 20
    resid = y.clone()
    resid[torch.arange(len(y)), y.argmax(dim=1)] = 0
    assert abs(resid.std().item() - 1.0) < 0.05


def test_epoch_indices_flags_only_extra_copies():
    idx, flag = epoch_indices(1000, 500, "cpu")
    assert len(idx) == 1500 and int(flag.sum()) == 500
    assert set(idx[~flag].tolist()) == set(range(1000))       # every original exactly once


def test_batch_standardization_matches_offline_standardizer():
    rng = np.random.default_rng(3)
    x = rng.normal(5, 2, size=(1000, 50)).astype(np.float32)
    std = Standardizer().fit(x)
    online = (torch.from_numpy(x) - torch.from_numpy(std.mean)) / torch.from_numpy(std.std)
    assert np.allclose(online.numpy(), std.transform(x), atol=1e-5)


def test_snr_finds_the_leaking_sample():
    rng = np.random.default_rng(4)
    v = rng.integers(0, 256, 30_000)
    x = rng.normal(0, 1, (30_000, 300)).astype(np.float32)
    x[:, 123] += (v % 16)                     # leaks part of the value
    s = snr(x, v)
    assert int(np.argmax(s)) == 123 and s[123] > 10 * np.median(s)
