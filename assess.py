"""Assess the side-channel resilience of one countermeasure configuration.

The tool attacks a protected AES trace set with several attacker profiles
(standard, shift-aware, noise-aware, combined), reusing any matching trained
runs and training only what is missing, then writes a self-contained HTML
security report and opens it in the browser.

    # emulated condition on ASCADr (reuses the experiment runs):
    python assess.py --data data/ascad-variable.h5 --desync 100 --noise 2

    # a real protected trace set, no emulation, standard attacker only:
    python assess.py --data data/my_device.h5 --profiles none --seeds 0 --open

Attacker profiles and their augmentation parameters come from a config
(default configs/main_matrix.json), so the assessment uses the same fixed
model and the validated augmentation settings as the experiments.
"""
import argparse
import datetime as dt
import html
import json
import subprocess
import sys
import webbrowser
from base64 import b64encode
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_experiments import status, train_command
from sca.assess import (PROFILES, ProfileResult, classify, describe_profile,
                        recommendation)
from sca.runs import describe, load_result, run_name

VERDICT_COLOR = {"WEAK": "#c0392b", "MODERATE": "#d68910", "RESISTANT": "#1e8449"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="ASCAD-format .h5 trace set to assess")
    p.add_argument("--config", default="configs/main_matrix.json")
    p.add_argument("--desync", type=int, default=0, help="emulated desync (0 = none)")
    p.add_argument("--noise", type=float, default=0.0, help="emulated Gaussian noise (0 = none)")
    p.add_argument("--profiles", nargs="+", default=list(PROFILES),
                   choices=list(PROFILES), help="attacker profiles to evaluate")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="override seeds from config")
    p.add_argument("--results", default=None, help="override results dir from config")
    p.add_argument("--out", default="results/assessments")
    p.add_argument("--train-missing", dest="train_missing", action="store_true", default=True)
    p.add_argument("--no-train-missing", dest="train_missing", action="store_false",
                   help="only use already-finished runs; skip profiles that need training")
    p.add_argument("--open", action="store_true", help="open the report in a browser")
    return p.parse_args()


def jobs_for(cfg, desync, noise, profiles, seeds):
    jobs = []
    for strategy in profiles:
        d_aug = cfg["delta_aug"] if strategy in ("shift", "combined") else 0
        s_aug = cfg["sigma_aug"] if strategy in ("noise", "combined") else 0.0
        if strategy != "none" and (d_aug is None or s_aug is None):
            sys.exit("Augmentation values are not set in the config. Run tools/select_aug.py --write first.")
        for seed in seeds:
            name = run_name(desync, noise, strategy, d_aug or 0, s_aug or 0.0, seed)
            expected = dict(cfg["train_args"], desync=desync, noise=noise, aug=strategy,
                            delta_aug=int(d_aug or 0), sigma_aug=float(s_aug or 0.0), seed=seed)
            jobs.append({"strategy": strategy, "seed": seed, "name": name, "expected": expected})
    return jobs


def ensure_run(cfg, job, data, train_missing):
    state, _ = status(cfg, job)
    if state == "done":
        return True
    if state == "conflict":
        print(f"  ! {job['name']} exists with different settings; skipping.")
        return False
    if not train_missing:
        print(f"  - {job['name']} not available (training disabled).")
        return False
    print(f"  training {job['name']} ...", flush=True)
    cmd = train_command(dict(cfg, data=data), job)
    if subprocess.run(cmd).returncode != 0:
        print(f"  ! training failed for {job['name']}.")
        return False
    return True


def collect_profiles(cfg, jobs, results_dir):
    by_strategy = {}
    for job in jobs:
        r = load_result(results_dir / job["name"])
        if r is None:
            continue
        curve_path = results_dir / job["name"] / "attack_ge_curve.npy"
        by_strategy.setdefault(job["strategy"], {})[job["seed"]] = {
            "n": r["attack_traces_to_ge1"], "ge": r["attack_ge_at_budget"],
            "curve": np.load(curve_path) if curve_path.exists() else None}
    return [ProfileResult(s, PROFILES[s], seeds) for s, seeds in by_strategy.items() if seeds]


def ge_figure(profiles, budget):
    colors = {"none": "#555555", "shift": "#1f77b4", "noise": "#d62728", "combined": "#2ca02c"}
    fig, ax = plt.subplots(figsize=(7, 4))
    for p in profiles:
        curves = [r["curve"] for r in p.seeds.values() if r["curve"] is not None]
        if not curves:
            continue
        c = np.vstack(curves)
        x = np.arange(1, c.shape[1] + 1)
        ax.plot(x, np.median(c, axis=0), color=colors[p.strategy], label=p.label)
        if len(c) > 1:
            ax.fill_between(x, c.min(0), c.max(0), color=colors[p.strategy], alpha=0.15, lw=0)
    ax.axhline(1, color="grey", ls="--", lw=0.8)
    ax.set(xlabel="attack traces", ylabel="guessing entropy", xscale="log", yscale="log",
           title="Key rank vs. attack traces (median; band: min-max over seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    from io import BytesIO
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return b64encode(buf.getvalue()).decode()


def build_html(data, desync, noise, cfg, profiles, verdict, reason, budget, seeds):
    rows = ""
    for p in sorted(profiles, key=lambda p: list(PROFILES).index(p.strategy)):
        state = ("recovered" if p.recovered_seeds == len(p.seeds)
                 else "partial" if p.any_recovered else "resisted")
        badge = {"recovered": VERDICT_COLOR["WEAK"], "partial": VERDICT_COLOR["MODERATE"],
                 "resisted": VERDICT_COLOR["RESISTANT"]}[state]
        cells = "".join(f"<td>{html.escape(describe(r['n'], r['ge']))}</td>"
                        for _, r in sorted(p.seeds.items()))
        rows += (f"<tr><td style='text-align:left'>{html.escape(p.label)}</td>"
                 f"<td><span class='badge' style='background:{badge}'>{state}</span></td>"
                 f"{cells}<td>{html.escape(describe_profile(p, budget))}</td></tr>")
    seed_heads = "".join(f"<th>seed {s}</th>" for s in seeds)
    emu = (f"desync = {desync} samples, Gaussian noise sigma = {noise:g} (emulated in software)"
           if desync or noise else "none (traces assessed as supplied)")
    color = VERDICT_COLOR[verdict]
    a = cfg["train_args"]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SCA-Resilience assessment</title><style>
:root{{color-scheme:light dark;--fg:#1a1a1a;--bg:#ffffff;--muted:#666;--line:#ddd;--card:#f7f7f8}}
@media (prefers-color-scheme:dark){{:root{{--fg:#e6e6e6;--bg:#1a1a1a;--muted:#9a9a9a;--line:#333;--card:#242424}}}}
body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:860px;margin:2rem auto;
padding:0 1rem;color:var(--fg);background:var(--bg);line-height:1.5}}
h1{{font-size:1.5rem;margin-bottom:.2rem}} .muted{{color:var(--muted);font-size:.9rem}}
.verdict{{border-left:6px solid {color};background:var(--card);padding:1rem 1.2rem;border-radius:6px;margin:1.2rem 0}}
.verdict h2{{margin:0 0 .3rem;color:{color};font-size:1.3rem}}
table{{border-collapse:collapse;width:100%;margin:1rem 0;font-size:.92rem}}
th,td{{border:1px solid var(--line);padding:.45rem .6rem;text-align:center}}
th{{background:var(--card)}} .badge{{color:#fff;padding:.1rem .5rem;border-radius:10px;font-size:.8rem}}
img{{max-width:100%;border:1px solid var(--line);border-radius:6px;margin:.5rem 0}}
code{{background:var(--card);padding:.1rem .3rem;border-radius:3px}}
dl{{display:grid;grid-template-columns:auto 1fr;gap:.2rem 1rem;font-size:.9rem}}
dt{{color:var(--muted)}} footer{{color:var(--muted);font-size:.82rem;margin-top:2rem;border-top:1px solid var(--line);padding-top:1rem}}
</style></head><body>
<h1>Side-channel resilience assessment</h1>
<p class="muted">Generated {dt.datetime.now():%Y-%m-%d %H:%M} by SCA-Resilience</p>
<div class="verdict"><h2>{verdict}</h2><p>{html.escape(reason)}</p>
<p>{html.escape(recommendation(profiles, verdict))}</p></div>
<h3>Configuration under test</h3>
<dl><dt>Trace set</dt><dd><code>{html.escape(Path(data).name)}</code> (masked AES)</dd>
<dt>Hiding countermeasures</dt><dd>{html.escape(emu)}</dd>
<dt>Attack budget</dt><dd>{budget} attack traces</dd>
<dt>Attacker model</dt><dd>profiling CNN ({a['epochs']} epochs, lr {a['lr']}), {len(seeds)} seeds</dd>
<dt>Augmentation</dt><dd>delta_aug = {cfg['delta_aug']}, sigma_aug = {cfg['sigma_aug']}</dd></dl>
<h3>Attacker profiles</h3>
<table><thead><tr><th style="text-align:left">Attacker</th><th>result</th>{seed_heads}<th>summary</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class="muted">"recovered" = key found in every seed within budget; "partial" = some seeds; "resisted" = none.</p>
<h3>Key rank vs. attack traces</h3>
<img src="data:image/png;base64,{ge_figure(profiles, budget)}" alt="guessing entropy curves">
<footer>Hiding effects are emulated in software on measured traces; this approximates, but is not,
a physical countermeasure implementation. Masking is a property of the dataset. A "resisted"
result holds only for the evaluated attacker set, budget and leakage model, and is not a proof
of security. Method: Li and Perin (2024); dataset: ASCADr (Benadjila et al., 2020).</footer>
</body></html>"""


def main():
    args = parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.results:
        cfg["results"] = args.results
    results_dir = Path(cfg["results"])
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    budget = cfg["train_args"]["budget"]

    print(f"Assessing {Path(args.data).name} | desync={args.desync} noise={args.noise:g} "
          f"| profiles {args.profiles} | seeds {seeds}")
    jobs = jobs_for(cfg, args.desync, args.noise, args.profiles, seeds)
    for job in jobs:
        ensure_run(dict(cfg, data=args.data), job, args.data, args.train_missing)

    profiles = collect_profiles(cfg, jobs, results_dir)
    if not profiles:
        sys.exit("No attacker profile could be evaluated (no finished runs).")
    verdict, reason = classify(profiles, budget)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"d{args.desync}_s{args.noise:g}"
    report = out_dir / f"assessment_{tag}.html"
    report.write_text(build_html(args.data, args.desync, args.noise, cfg, profiles,
                                 verdict, reason, budget, seeds), encoding="utf-8")
    summary = {"data": Path(args.data).name, "desync": args.desync, "noise": args.noise,
               "budget": budget, "seeds": seeds, "verdict": verdict, "reason": reason,
               "profiles": {p.strategy: {"recovered_seeds": p.recovered_seeds,
                                         "n_seeds": len(p.seeds),
                                         "best": describe(p.best["n"], p.best["ge"])}
                            for p in profiles}}
    (out_dir / f"assessment_{tag}.json").write_text(json.dumps(summary, indent=2))

    print(f"\nVerdict: {verdict} - {reason}")
    print(f"Report: {report}")
    if args.open:
        webbrowser.open(report.resolve().as_uri())


if __name__ == "__main__":
    main()
