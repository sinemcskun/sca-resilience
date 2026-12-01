"""Helpers shared by train.py, the experiment runner and the analysis tools."""
import json
import math
from pathlib import Path

# Fields that must match for an existing run to be reused by the runner.
REUSE_KEYS = ("model", "leakage_model", "n_profiling", "n_val", "n_attack", "budget",
              "epochs", "batch_size", "lr", "desync", "noise", "hiding_seed",
              "aug", "delta_aug", "sigma_aug", "aug_ratio", "seed")


def run_name(desync: int, noise: float, aug: str, delta_aug: int = 0,
             sigma_aug: float = 0.0, seed: int = 0) -> str:
    """Directory name of a run, e.g. d100_s2_combined_da50_sa0.5_seed1."""
    name = f"d{int(desync)}_s{float(noise):g}_{aug}"
    if aug in ("shift", "combined"):
        name += f"_da{int(delta_aug)}"
    if aug in ("noise", "combined"):
        name += f"_sa{float(sigma_aug):g}"
    return name + f"_seed{int(seed)}"


def outcome_key(traces_to_ge1, ge_at_budget) -> tuple:
    """Sort key for the two-stage comparison rule (lower is better).

    1. Runs that reach stable GE = 1 within the budget beat runs that do not,
       and among them fewer traces is better.
    2. Runs that do not recover are ordered by GE at the budget.
    """
    if traces_to_ge1 is not None:
        return (0, float(traces_to_ge1))
    return (1, float(ge_at_budget) if ge_at_budget is not None else math.inf)


def describe(traces_to_ge1, ge_at_budget) -> str:
    if traces_to_ge1 is not None:
        return f"N={traces_to_ge1}"
    return f"not rec. (GE {ge_at_budget:.1f})"


def load_result(run_dir: Path) -> dict | None:
    path = Path(run_dir) / "result.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None          # interrupted while writing; treated as not done


def config_matches(result: dict, expected: dict) -> tuple[bool, list[str]]:
    """Check that a finished run used the expected settings."""
    cfg = result.get("config", {})
    diffs = []
    for k in REUSE_KEYS:
        if k not in expected:
            continue
        a, b = cfg.get(k), expected[k]
        same = (math.isclose(float(a), float(b)) if isinstance(b, (int, float))
                and isinstance(a, (int, float)) else a == b)
        if not same:
            diffs.append(f"{k}: found {a!r}, expected {b!r}")
    return not diffs, diffs
