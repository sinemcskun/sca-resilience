"""Unit tests for the AES table and the guessing-entropy implementation."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sca.aes import SBOX  # noqa: E402
from sca.metrics import guessing_entropy, traces_to_ge1  # noqa: E402


def _reference_sbox():
    """Compute the AES S-box from its definition (GF(2^8) inverse + affine map)."""
    def gmul(a, b):
        r = 0
        while b:
            if b & 1:
                r ^= a
            a = ((a << 1) ^ 0x1B) & 0xFF if a & 0x80 else a << 1
            b >>= 1
        return r
    inv = [0] * 256
    for a in range(1, 256):
        inv[a] = next(b for b in range(1, 256) if gmul(a, b) == 1)
    rotl = lambda x, s: ((x << s) | (x >> (8 - s))) & 0xFF  # noqa: E731
    return np.array([b ^ rotl(b, 1) ^ rotl(b, 2) ^ rotl(b, 3) ^ rotl(b, 4) ^ 0x63
                     for b in inv], dtype=np.uint8)


def test_sbox_matches_definition():
    assert np.array_equal(SBOX, _reference_sbox())


def _log_probs_for(labels, n_classes=256, confidence=0.9):
    lp = np.full((len(labels), n_classes), np.log((1 - confidence) / (n_classes - 1)))
    lp[np.arange(len(labels)), labels] = np.log(confidence)
    return lp


def test_perfect_model_recovers_key_quickly():
    rng = np.random.default_rng(1)
    key, pt = 0x3A, rng.integers(0, 256, 2000, dtype=np.uint8)
    lp = _log_probs_for(SBOX[pt ^ key].astype(np.int64))
    ge = guessing_entropy(lp, pt, key, n_traces=500, n_runs=20)
    n = traces_to_ge1(ge)
    assert n is not None and n <= 5
    assert ge[-1] == 1.0


def test_random_model_ranks_are_unbiased():
    # With an uninformative model the rank of a fixed key depends on one random
    # draw of the trace pool, so instead average over every possible correct
    # key: without ties the mean rank must be exactly (1 + 256) / 2 = 128.5.
    rng = np.random.default_rng(2)
    pt = rng.integers(0, 256, 1000, dtype=np.uint8)
    lp = np.log(rng.dirichlet(np.ones(256), size=1000))
    final = [guessing_entropy(lp, pt, k, n_traces=300, n_runs=3)[-1] for k in range(256)]
    assert abs(np.mean(final) - 128.5) < 1e-6


def test_traces_to_ge1_requires_stability():
    ge = np.array([5, 1, 2, 1, 1, 1], dtype=float)
    assert traces_to_ge1(ge) == 4
    assert traces_to_ge1(np.array([3, 1, 1, 2], dtype=float)) is None
