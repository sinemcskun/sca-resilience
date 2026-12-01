"""Select augmentation parameters on the VALIDATION set (never the attack set).

Shift is tuned on the desync-only condition (E2), noise on the noise-only
condition (E3), one seed each. The selected values are then reused, without
further tuning, by all augmentation strategies in E4 (shift-only, noise-only
and combined), so no strategy gets an extra tuning budget there.

Ranking uses the two-stage rule: stable GE = 1 within the budget first
(fewer traces is better), otherwise lower GE at the budget.

Runs trained with older code have no stored validation result; for them the
validation GE is recomputed from model.pt with the same procedure
(100 random subsets, GE seed 1000).

    python run_experiments.py --config configs/tuning.json      # train the grid
    python tools/select_aug.py --write                           # select, store in main config

The candidate values are read from configs/tuning.json unless given explicitly.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sca.evaluation import ge_summary, load_model, predict_log_probs, prepare_condition  # noqa: E402
from sca.runs import describe, load_result, outcome_key, run_name  # noqa: E402

_CACHE = {}


def validation_outcome(run_dir: Path, result: dict, device) -> tuple:
    if "val_ge_at_budget" in result:
        return result["val_traces_to_ge1"], result["val_ge_at_budget"]
    cfg = result["config"]
    key = (cfg["desync"], cfg["noise"], cfg["hiding_seed"], cfg["n_profiling"])
    if key not in _CACHE:
        print(f"  preparing condition desync={cfg['desync']} noise={cfg['noise']:g} ...", flush=True)
        _CACHE[key] = prepare_condition(cfg["data"], cfg["desync"], cfg["noise"],
                                        cfg["hiding_seed"], cfg["n_profiling"], cfg["n_val"],
                                        cfg["n_attack"], cfg["leakage_model"])[0]
    ds = _CACHE[key]
    model = load_model(run_dir / "model.pt", cfg["model"], ds.n_samples, ds.n_classes, device)
    val = ge_summary(predict_log_probs(model, ds.validation.x, device), ds.validation,
                     cfg["budget"], 100, cfg["leakage_model"], seed=1000)
    return val["traces_to_ge1"], val["ge_at_budget"]


def rank(results_dir: Path, label: str, names: dict, device) -> object:
    print(f"\n{label}")
    rows = []
    for value, name in names.items():
        run_dir = results_dir / name
        result = load_result(run_dir)
        if result is None:
            print(f"  {name:<40} missing")
            continue
        n, ge = validation_outcome(run_dir, result, device)
        rows.append((outcome_key(n, ge), value, name, describe(n, ge)))
    for _, value, name, text in sorted(rows, key=lambda r: r[0]):
        print(f"  {name:<40} validation: {text}")
    candidates = [r for r in rows if r[1] is not None]
    if not candidates:
        return None
    best = min(candidates, key=lambda r: r[0])
    print(f"  -> selected: {best[1]}")
    return best[1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results")
    p.add_argument("--config", default="configs/main_matrix.json")
    p.add_argument("--tuning-config", default="configs/tuning.json")
    p.add_argument("--delta-aug", type=int, nargs="+", default=None)
    p.add_argument("--sigma-aug", type=float, nargs="+", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--write", action="store_true", help="store the selection in the config file")
    a = p.parse_args()

    cfg = json.loads(Path(a.config).read_text())
    grid = {}
    if Path(a.tuning_config).exists():
        for exp in json.loads(Path(a.tuning_config).read_text())["experiments"]:
            grid.update({k: v for k, v in exp.items() if k.endswith("_aug_values")})
    a.delta_aug = a.delta_aug or grid.get("delta_aug_values", [25, 50, 100])
    a.sigma_aug = a.sigma_aug or grid.get("sigma_aug_values", [0.5, 1, 2, 3])
    d_hid, s_hid = cfg["delta_hid"], cfg["sigma_hid"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = Path(a.results)

    shift_names = {None: run_name(d_hid, 0, "none", seed=a.seed)}
    shift_names.update({d: run_name(d_hid, 0, "shift", d, 0, a.seed) for d in a.delta_aug})
    noise_names = {None: run_name(0, s_hid, "none", seed=a.seed)}
    noise_names.update({s: run_name(0, s_hid, "noise", 0, s, a.seed) for s in a.sigma_aug})

    best_d = rank(res, f"Shift augmentation on E2 (desync={d_hid}), seed {a.seed}", shift_names, device)
    best_s = rank(res, f"Noise augmentation on E3 (noise={s_hid:g}), seed {a.seed}", noise_names, device)

    if a.write and best_d is not None and best_s is not None:
        cfg["delta_aug"], cfg["sigma_aug"] = int(best_d), float(best_s)
        cfg["selection_note"] = (f"Selected on validation (seed {a.seed}) by tools/select_aug.py: "
                                 f"delta_aug in {a.delta_aug}, sigma_aug in {a.sigma_aug}.")
        Path(a.config).write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"\nWrote delta_aug={best_d}, sigma_aug={best_s:g} to {a.config}")
    elif a.write:
        print("\nSelection incomplete; config not changed.")


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
