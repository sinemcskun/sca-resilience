"""Aggregate finished runs of the experiment matrix into tables and plots.

Reports the ATTACK-set outcome of every run (validation was used only for
selection) and evaluates the proposal's hypotheses with the two-stage rule
(stable GE = 1 within budget first, fewer traces better; otherwise lower GE
at the budget), paired by training seed:

  H1  each hiding condition (E2, E3, E4) under standard training is worse
      than the clean baseline E1 under standard training;
  H2  in E4, combined augmentation beats both shift-only and noise-only in
      the majority of seeds;
  RQ3 variability across seeds and whether pairwise winners are consistent.

    python tools/aggregate.py --config configs/main_matrix.json
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_experiments import build_jobs, status  # noqa: E402
from sca.runs import describe, load_result, outcome_key  # noqa: E402

STRATEGY_ORDER = ["none", "shift", "noise", "combined"]
LABEL = {"none": "standard", "shift": "shift aug.", "noise": "noise aug.", "combined": "combined aug."}
COLOR = {"none": "#555555", "shift": "#1f77b4", "noise": "#d62728", "combined": "#2ca02c"}


def collect(cfg):
    runs = defaultdict(dict)        # (exp, strategy) -> seed -> record
    missing = []
    for job in build_jobs(cfg):
        state, _ = status(cfg, job)
        if state != "done":
            missing.append(job["name"])
            continue
        run_dir = Path(cfg["results"]) / job["name"]
        r = load_result(run_dir)
        curve_path = run_dir / "attack_ge_curve.npy"
        runs[(job["exp"], job["strategy"])][job["seed"]] = {
            "name": job["name"],
            "n": r["attack_traces_to_ge1"],
            "ge": r["attack_ge_at_budget"],
            "val_n": r.get("val_traces_to_ge1"),
            "val_ge": r.get("val_ge_at_budget"),
            "minutes": r.get("run_minutes"),
            "curve": np.load(curve_path) if curve_path.exists() else None,
        }
    return runs, missing


def paired(runs, a, b):
    """Per-seed comparison of config a vs b: list of (seed, 'a'|'b'|'tie')."""
    out = []
    for seed in sorted(set(runs.get(a, {})) & set(runs.get(b, {}))):
        ka = outcome_key(runs[a][seed]["n"], runs[a][seed]["ge"])
        kb = outcome_key(runs[b][seed]["n"], runs[b][seed]["ge"])
        out.append((seed, "a" if ka < kb else "b" if kb < ka else "tie"))
    return out


def fmt_pairs(pairs, a_label, b_label):
    if not pairs:
        return "no paired seeds yet"
    wins = sum(w == "a" for _, w in pairs)
    detail = ", ".join(f"seed {s}: {a_label if w == 'a' else b_label if w == 'b' else 'tie'}"
                       for s, w in pairs)
    return f"{a_label} better in {wins}/{len(pairs)} seeds ({detail})"


def main():
    if hasattr(sys.stdout, "reconfigure"):          # safe printing on Windows consoles
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/main_matrix.json")
    p.add_argument("--out", default=None, help="output folder (default: <results>/summary)")
    a = p.parse_args()

    cfg = json.loads(Path(a.config).read_text())
    out_dir = Path(a.out or Path(cfg["results"]) / "summary")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs, missing = collect(cfg)
    exps = [e["id"] for e in cfg["experiments"]]
    budget = cfg["train_args"]["budget"]

    lines = ["# SCA-Resilience — experiment summary", "",
             f"Conditions: delta_hid = {cfg['delta_hid']}, sigma_hid = {cfg['sigma_hid']} | "
             f"augmentation: delta_aug = {cfg['delta_aug']}, sigma_aug = {cfg['sigma_aug']} | "
             f"budget {budget} attack traces | seeds {cfg['seeds']}", ""]
    if missing:
        lines += [f"**Incomplete:** {len(missing)} runs not finished yet.", ""]

    # ---- per-configuration table -------------------------------------------
    lines += ["## Attack-set outcome per configuration", "",
              "| Experiment | Training | " + " | ".join(f"Seed {s}" for s in cfg["seeds"])
              + " | Recovered | Median outcome | GE@budget mean ± sd |",
              "| --- | --- | " + " | ".join("---" for _ in cfg["seeds"]) + " | --- | --- | --- |"]
    csv_rows = []
    for exp in sorted(exps, key=lambda e: int(e[1:])):
        for strat in STRATEGY_ORDER:
            recs = runs.get((exp, strat))
            if not recs:
                continue
            cells = [describe(recs[s]["n"], recs[s]["ge"]) if s in recs else "—" for s in cfg["seeds"]]
            ordered = sorted(recs.values(), key=lambda r: outcome_key(r["n"], r["ge"]))
            med = ordered[(len(ordered) - 1) // 2]
            ges = np.array([r["ge"] for r in recs.values()])
            lines.append(f"| {exp} | {LABEL[strat]} | " + " | ".join(cells)
                         + f" | {sum(r['n'] is not None for r in recs.values())}/{len(recs)}"
                         + f" | {describe(med['n'], med['ge'])} | {ges.mean():.2f} ± {ges.std():.2f} |")
            for s, r in recs.items():
                csv_rows.append({"experiment": exp, "training": strat, "seed": s, "run": r["name"],
                                 "attack_traces_to_ge1": r["n"], "attack_ge_at_budget": r["ge"],
                                 "val_traces_to_ge1": r["val_n"], "val_ge_at_budget": r["val_ge"],
                                 "run_minutes": r["minutes"]})

    # ---- hypotheses -------------------------------------------------------------
    lines += ["", "## Hypotheses (paired by seed, two-stage rule)", ""]
    for exp in ("E2", "E3", "E4"):
        pr = paired(runs, ("E1", "none"), (exp, "none"))
        lines.append(f"- **H1, {exp} vs E1 (standard training):** "
                     + fmt_pairs(pr, "E1 (no hiding)", exp))
    for other in ("shift", "noise"):
        pr = paired(runs, ("E4", "combined"), ("E4", other))
        lines.append(f"- **H2, E4 combined vs {other}-only:** " + fmt_pairs(pr, "combined", f"{other}-only"))
    both = [s for s in cfg["seeds"]
            if all(dict(paired(runs, ("E4", "combined"), ("E4", o))).get(s) == "a" for o in ("shift", "noise"))]
    n_pairs = len(set(runs.get(("E4", "combined"), {})) & set(runs.get(("E4", "shift"), {}))
                  & set(runs.get(("E4", "noise"), {})))
    if n_pairs:
        verdict = "supported" if len(both) > n_pairs / 2 else "not supported"
        lines.append(f"- **H2 overall:** combined beats both single-type strategies in "
                     f"{len(both)}/{n_pairs} seeds → {verdict} (majority rule).")

    lines += ["", "## Effect of augmentation (paired by seed)", ""]
    for exp, strat in (("E2", "shift"), ("E3", "noise"), ("E4", "shift"), ("E4", "noise"), ("E4", "combined")):
        pr = paired(runs, (exp, strat), (exp, "none"))
        lines.append(f"- **{exp}, {LABEL[strat]} vs standard:** " + fmt_pairs(pr, LABEL[strat], "standard"))

    lines += ["", "## RQ3: variability across seeds", ""]
    for (exp, strat), recs in sorted(runs.items(), key=lambda kv: (kv[0][0], STRATEGY_ORDER.index(kv[0][1]))):
        if len(recs) < 2:
            continue
        ns = [r["n"] for r in recs.values() if r["n"] is not None]
        span = f"N range {min(ns)}–{max(ns)}" if len(ns) == len(recs) else \
            f"{len(ns)}/{len(recs)} recovered"
        ges = [r["ge"] for r in recs.values()]
        lines.append(f"- {exp} {LABEL[strat]}: {span}; GE@budget range {min(ges):.2f}–{max(ges):.2f}")

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        if csv_rows:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
            w.writeheader()
            w.writerows(csv_rows)

    # ---- figure 1: GE curves per experiment (median over seeds, min-max band) ----
    fig, axes = plt.subplots(1, len(exps), figsize=(4.2 * len(exps), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, exp in zip(axes, sorted(exps, key=lambda e: int(e[1:]))):
        for strat in STRATEGY_ORDER:
            curves = [r["curve"] for r in runs.get((exp, strat), {}).values() if r["curve"] is not None]
            if not curves:
                continue
            c = np.vstack(curves)
            x = np.arange(1, c.shape[1] + 1)
            ax.plot(x, np.median(c, axis=0), color=COLOR[strat], label=f"{LABEL[strat]} (n={len(c)})")
            if len(c) > 1:
                ax.fill_between(x, c.min(axis=0), c.max(axis=0), color=COLOR[strat], alpha=0.15, lw=0)
        ax.axhline(1, color="grey", ls="--", lw=0.8)
        ax.set(title=exp, xlabel="attack traces", yscale="log", xscale="log")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("GE (median; band: min–max over seeds)")
    fig.tight_layout()
    fig.savefig(out_dir / "ge_curves.png", dpi=150)

    # ---- figure 2: outcome per configuration and seed (two-stage rule) ------------
    # Top: traces to stable GE = 1 for runs that recovered the key.
    # Bottom: GE at the budget for every run (1 = recovered).
    configs = [(e, s) for e in sorted(exps, key=lambda e: int(e[1:])) for s in STRATEGY_ORDER
               if runs.get((e, s))]
    markers = ["o", "s", "^", "D", "v"]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(max(6, 1.1 * len(configs)), 6), sharex=True)
    for i, (exp, strat) in enumerate(configs):
        recs = sorted(runs[(exp, strat)].items())
        for j, (seed, r) in enumerate(recs):
            xpos = i + (j - (len(recs) - 1) / 2) * 0.14
            m = markers[j % len(markers)]
            if r["n"] is not None:
                top.scatter(xpos, r["n"], color=COLOR[strat], marker=m, s=34, zorder=3)
            bottom.scatter(xpos, r["ge"], color=COLOR[strat], marker=m, s=34, zorder=3)
    top.axhline(budget, color="grey", ls="--", lw=0.8)
    top.set(ylabel="traces to stable GE = 1", yscale="log", ylim=(None, budget * 1.3),
            title=f"Attack-set outcome per run (marker = seed; budget {budget} traces)")
    bottom.axhline(1, color="grey", ls="--", lw=0.8)
    bottom.set(ylabel=f"GE at {budget} traces", yscale="log", ylim=(0.8, 256))
    bottom.set_xticks(range(len(configs)), [f"{e}\n{LABEL[s]}" for e, s in configs], fontsize=8)
    for ax in (top, bottom):
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "outcomes.png", dpi=150)

    print((out_dir / "summary.md").read_text(encoding="utf-8"))
    print(f"Saved summary.md, summary.csv, ge_curves.png, outcomes.png to {out_dir}")


if __name__ == "__main__":
    main()
