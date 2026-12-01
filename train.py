"""Train the fixed CNN under an emulated hiding condition and evaluate GE.

Examples (defaults = configuration frozen on Day 1: CNN, Adam lr 1e-3, batch 400, 100 epochs):
    python train.py --data data/ascad-variable.h5                                  # E1 baseline
    python train.py --data data/ascad-variable.h5 --desync 100                     # E2, standard
    python train.py --data data/ascad-variable.h5 --desync 100 --aug shift --delta-aug 50
    python train.py --data data/ascad-variable.h5 --noise 3 --aug noise --sigma-aug 0.5
    python train.py --data data/ascad-variable.h5 --desync 100 --noise 3 --aug combined \
                    --delta-aug 50 --sigma-aug 0.5                                  # E4, combined
"""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from sca.augment import MODES, Augmenter, epoch_indices
from sca.evaluation import ge_summary, predict_log_probs, prepare_condition
from sca.metrics import guessing_entropy, traces_to_ge1
from sca.runs import run_name
from sca.model import build_model, count_parameters


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="path to ascad-variable.h5")
    p.add_argument("--model", default="cnn", choices=["cnn", "mlp"])
    p.add_argument("--leakage-model", default="ID", choices=["ID", "HW"])
    p.add_argument("--n-profiling", type=int, default=200_000)
    p.add_argument("--n-val", type=int, default=5_000)
    p.add_argument("--n-attack", type=int, default=5_000)
    p.add_argument("--budget", type=int, default=3_000, help="attack-trace budget for GE")
    p.add_argument("--ge-runs", type=int, default=100, help="random subsets averaged for GE")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=400)
    p.add_argument("--lr", type=float, default=1e-3)
    # emulated hiding countermeasure (property of the target device; all splits)
    p.add_argument("--desync", type=int, default=0, help="delta_hid: max desync in samples")
    p.add_argument("--noise", type=float, default=0.0, help="sigma_hid: Gaussian noise std (raw scale)")
    p.add_argument("--hiding-seed", type=int, default=12345,
                   help="fixed so every run sees the same emulated device traces")
    # training-time data augmentation (training data only)
    p.add_argument("--aug", default="none", choices=MODES)
    p.add_argument("--delta-aug", type=int, default=0, help="max augmentation shift (samples)")
    p.add_argument("--sigma-aug", type=float, default=0.0, help="augmentation noise std (raw scale)")
    p.add_argument("--aug-ratio", type=float, default=0.5,
                   help="augmented traces per epoch, as a fraction of the profiling set")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=10, help="validation GE every N epochs (0=off)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data-on-gpu", action="store_true",
                   help="keep profiling traces on the GPU (~1.1 GB for 200k traces)")
    p.add_argument("--deterministic", action="store_true", help="slower, bit-reproducible cuDNN")
    p.add_argument("--out", default="results")
    p.add_argument("--name", default=None, help="run name (default built from the condition)")
    return p.parse_args()


def set_seed(seed: int, deterministic: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def main():
    args = parse_args()
    set_seed(args.seed, args.deterministic)
    device = torch.device(args.device)
    aug = Augmenter(args.aug, args.delta_aug, args.sigma_aug)
    name = args.name or run_name(args.desync, args.noise, args.aug,
                                 args.delta_aug, args.sigma_aug, args.seed)
    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data -------------------------------------------------------------
    t0 = time.time()
    ds, std = prepare_condition(args.data, args.desync, args.noise, args.hiding_seed,
                                args.n_profiling, args.n_val, args.n_attack,
                                leakage_model=args.leakage_model)
    print(f"Loaded data in {time.time() - t0:.1f}s | profiling {ds.profiling.x.shape} "
          f"| val {ds.validation.x.shape} | attack {ds.attack.x.shape} | classes {ds.n_classes}")
    print(f"Condition: desync={args.desync}, noise={args.noise:g} | augmentation: {args.aug} "
          f"(delta_aug={args.delta_aug}, sigma_aug={args.sigma_aug:g}, ratio={args.aug_ratio:g})")
    print(f"Attack key byte {ds.target_byte}: 0x{int(ds.attack.key[0]):02X}")

    # Profiling traces stay in the RAW scale so augmentation uses the same units
    # as the hiding parameters; each batch is standardized after augmentation.
    x_prof = torch.from_numpy(ds.profiling.x)
    y_prof = torch.from_numpy(ds.profiling.y)
    if args.data_on_gpu:
        x_prof, y_prof = x_prof.to(device), y_prof.to(device)
    elif device.type == "cuda":
        x_prof, y_prof = x_prof.pin_memory(), y_prof.pin_memory()
    mean = torch.from_numpy(std.mean).to(device)
    scale = torch.from_numpy(std.std).to(device)
    x_val = torch.from_numpy(ds.validation.x).to(device)
    y_val = torch.from_numpy(ds.validation.y).to(device)

    # ---- model ------------------------------------------------------------
    model = build_model(args.model, ds.n_samples, ds.n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    print(f"Model {args.model}: {count_parameters(model):,} parameters | device {device}")

    history = {"epoch": [], "train_loss": [], "val_loss": [], "epoch_seconds": [],
               "val_ge_epoch": [], "val_ge_at_budget": []}
    n = len(x_prof)
    val_budget = min(args.budget, len(ds.validation.x))

    # ---- training ---------------------------------------------------------
    for epoch in range(1, args.epochs + 1):
        model.train()
        sync(device)
        t_ep = time.time()
        n_aug = int(round(args.aug_ratio * n)) if aug.active else 0
        order, is_aug = epoch_indices(n, n_aug, x_prof.device)
        total, seen = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            xb = x_prof[idx].to(device, non_blocking=True)
            yb = y_prof[idx].to(device, non_blocking=True)
            if aug.active:
                flag = is_aug[i:i + args.batch_size].to(device)
                xb = torch.where(flag[:, None], aug(xb), xb)
            xb = (xb - mean) / scale
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            seen += len(idx)
        sync(device)
        ep_sec = time.time() - t_ep

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), y_val).item()
        history["epoch"].append(epoch)
        history["train_loss"].append(total / seen)
        history["val_loss"].append(val_loss)
        history["epoch_seconds"].append(ep_sec)
        msg = (f"epoch {epoch:3d}/{args.epochs} | train {total / seen:.4f} | "
               f"val {val_loss:.4f} | {ep_sec:.1f}s")

        if args.eval_every and (epoch % args.eval_every == 0 or epoch == args.epochs):
            lp = predict_log_probs(model, ds.validation.x, device)
            ge = guessing_entropy(lp, ds.validation.plaintext, int(ds.validation.key[0]),
                                  val_budget, n_runs=20, leakage_model=args.leakage_model)
            history["val_ge_epoch"].append(epoch)
            history["val_ge_at_budget"].append(float(ge[-1]))
            msg += f" | val GE@{val_budget}: {ge[-1]:.1f} | val N_GE=1: {traces_to_ge1(ge)}"
        print(msg, flush=True)

    # ---- final evaluation -------------------------------------------------
    # Validation: used for model / parameter selection (fixed GE seed).
    # Attack: reported only, never used for any selection.
    val = ge_summary(predict_log_probs(model, ds.validation.x, device), ds.validation,
                     args.budget, args.ge_runs, args.leakage_model, seed=1000)
    att = ge_summary(predict_log_probs(model, ds.attack.x, device), ds.attack,
                     args.budget, args.ge_runs, args.leakage_model, seed=args.seed)
    ge, n_ge1 = att["curve"], att["traces_to_ge1"]
    mean_epoch = float(np.mean(history["epoch_seconds"]))
    result = {
        "config": vars(args),
        "condition": {"desync": args.desync, "noise": args.noise, "aug": args.aug,
                      "delta_aug": args.delta_aug, "sigma_aug": args.sigma_aug,
                      "aug_ratio": args.aug_ratio, "seed": args.seed},
        "val_ge_at_budget": val["ge_at_budget"],
        "val_traces_to_ge1": val["traces_to_ge1"],
        "attack_ge_at_budget": att["ge_at_budget"],
        "attack_traces_to_ge1": n_ge1,          # None = not recovered within budget
        "recovered_within_budget": n_ge1 is not None,
        "mean_epoch_seconds": mean_epoch,
        "run_minutes": float(np.sum(history["epoch_seconds"])) / 60,
        "history": history,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    np.save(out_dir / "attack_ge_curve.npy", ge)
    np.save(out_dir / "val_ge_curve.npy", val["curve"])
    np.savez(out_dir / "standardizer.npz", mean=std.mean, std=std.std)
    torch.save(model.state_dict(), out_dir / "model.pt")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(np.arange(1, len(ge) + 1), ge)
    axes[0].axhline(1, color="grey", ls="--", lw=0.8)
    axes[0].set(xlabel="attack traces", ylabel="guessing entropy",
                title=f"Attack GE ({name})", yscale="log")
    axes[1].plot(history["epoch"], history["train_loss"], label="train")
    axes[1].plot(history["epoch"], history["val_loss"], label="validation")
    axes[1].set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "summary.png", dpi=130)

    print("\n=== Result ===")
    print(f"Validation: GE@{args.budget} {val['ge_at_budget']:.2f} | "
          f"N_GE=1 {val['traces_to_ge1'] or 'not recovered'}")
    print(f"GE at {args.budget} attack traces: {ge[-1]:.2f}")
    print(f"Traces to stable GE=1: {n_ge1 if n_ge1 else 'not recovered within budget'}")
    print(f"Mean epoch time: {mean_epoch:.1f}s -> one {args.epochs}-epoch run ~ "
          f"{mean_epoch * args.epochs / 60:.1f} min")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
