"""Preparing an emulated condition and (re-)evaluating trained models.

`prepare_condition` is the single place where a hiding condition is built, so
training and later re-evaluation see exactly the same traces.
"""
import numpy as np
import torch

from .data import Dataset, Standardizer, load_ascadr
from .hiding import apply_hiding
from .metrics import guessing_entropy, traces_to_ge1
from .model import build_model


def prepare_condition(data: str, desync: int, noise: float, hiding_seed: int,
                      n_profiling: int, n_val: int, n_attack: int,
                      leakage_model: str = "ID") -> tuple[Dataset, Standardizer]:
    """Load ASCADr, apply hiding to every split, standardize val/attack.

    Profiling traces are returned in the RAW scale (augmentation and batch
    standardization happen during training); validation and attack traces are
    standardized with statistics fitted on the (hidden) profiling traces.
    """
    ds = load_ascadr(data, n_profiling, n_val, n_attack, leakage_model=leakage_model)
    apply_hiding(ds, desync, noise, hiding_seed)
    std = Standardizer().fit(ds.profiling.x)
    for split in (ds.validation, ds.attack):
        split.x = std.transform(split.x)
    return ds, std


@torch.no_grad()
def predict_log_probs(model, x: np.ndarray, device, batch_size: int = 2000) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[i:i + batch_size]).to(device)
        out.append(torch.log_softmax(model(xb), dim=1).cpu())
    return torch.cat(out).numpy()


def ge_summary(log_probs, split, budget: int, n_runs: int, leakage_model: str,
               seed: int) -> dict:
    budget = min(budget, len(split.x))
    ge = guessing_entropy(log_probs, split.plaintext, int(split.key[0]), budget,
                          n_runs=n_runs, leakage_model=leakage_model, seed=seed)
    return {"curve": ge, "ge_at_budget": float(ge[-1]), "traces_to_ge1": traces_to_ge1(ge)}


def load_model(model_path, model_name: str, n_samples: int, n_classes: int, device):
    model = build_model(model_name, n_samples, n_classes).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model
