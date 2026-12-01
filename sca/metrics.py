"""Side-channel metrics: key rank, guessing entropy (GE) and N_{GE=1}.

GE follows the empirical definition used by Li and Perin (2024): the rank of
the correct key after accumulating log-probabilities over a random subset of
attack traces, averaged over many random subsets. Ranks are 1-based, so
GE = 1 means the correct key is ranked first in every run.
"""
import numpy as np

from .aes import SBOX, HW


def key_hypothesis_scores(log_probs: np.ndarray, plaintext: np.ndarray,
                          leakage_model: str = "ID") -> np.ndarray:
    """Map class log-probabilities (N, C) to key-hypothesis scores (N, 256).

    Entry [i, k] is log P(label | trace i) for the label that key guess k
    would produce with plaintext byte i.
    """
    guesses = np.arange(256, dtype=np.uint8)
    v = SBOX[np.bitwise_xor(plaintext[:, None], guesses[None, :])]   # (N, 256)
    labels = v if leakage_model == "ID" else HW[v]
    return np.take_along_axis(log_probs, labels.astype(np.int64), axis=1)


def guessing_entropy(log_probs: np.ndarray, plaintext: np.ndarray, correct_key: int,
                     n_traces: int, n_runs: int = 100, leakage_model: str = "ID",
                     seed: int = 0) -> np.ndarray:
    """Return GE as a function of the number of attack traces (length n_traces)."""
    scores = key_hypothesis_scores(log_probs, plaintext, leakage_model)
    n_total = scores.shape[0]
    if n_traces > n_total:
        raise ValueError(f"n_traces={n_traces} exceeds available traces ({n_total}).")
    rng = np.random.default_rng(seed)
    ranks = np.empty((n_runs, n_traces), dtype=np.float64)
    for r in range(n_runs):
        idx = rng.permutation(n_total)[:n_traces]
        cum = np.cumsum(scores[idx], axis=0)                 # (n_traces, 256)
        correct = cum[:, correct_key:correct_key + 1]
        # Rank = 1 + number of guesses with a strictly higher score.
        ranks[r] = 1 + (cum > correct).sum(axis=1)
    return ranks.mean(axis=0)


def traces_to_ge1(ge: np.ndarray) -> int | None:
    """Smallest number of traces after which GE stays at 1 (stable recovery).

    Returns None if GE never stabilises at 1 within the evaluated budget
    (reported as "not recovered within budget", i.e. censored).
    """
    at_one = ge <= 1.0 + 1e-9
    if not at_one[-1]:
        return None
    not_one = np.flatnonzero(~at_one)
    return 1 if len(not_one) == 0 else int(not_one[-1]) + 2


def snr(x: np.ndarray, values: np.ndarray, n_classes: int = 256) -> np.ndarray:
    """Signal-to-noise ratio per sample point for an intermediate value.

    SNR = Var_v(E[x | v]) / E_v[Var(x | v)], the usual leakage-assessment
    definition (Benadjila et al., 2020; Li and Perin, 2024, Fig. 2).
    """
    values = values.astype(np.int64)
    counts = np.bincount(values, minlength=n_classes).astype(np.float64)
    present = counts > 0
    sums = np.zeros((n_classes, x.shape[1]))
    sq = np.zeros((n_classes, x.shape[1]))
    for i in range(0, len(x), 20_000):              # one-hot matmul in chunks (fast, low memory)
        xb = x[i:i + 20_000].astype(np.float64)
        onehot = np.zeros((len(xb), n_classes))
        onehot[np.arange(len(xb)), values[i:i + 20_000]] = 1.0
        sums += onehot.T @ xb
        sq += onehot.T @ (xb * xb)
    means = sums[present] / counts[present, None]
    variances = sq[present] / counts[present, None] - means ** 2
    weights = counts[present] / counts[present].sum()
    signal = np.average((means - np.average(means, axis=0, weights=weights)) ** 2,
                        axis=0, weights=weights)
    noise = np.average(variances, axis=0, weights=weights)
    return signal / np.maximum(noise, 1e-12)
