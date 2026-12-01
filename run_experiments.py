"""Run the experiment matrix defined in a JSON config, resumably.

Each job calls train.py with the condition, augmentation strategy and seed.
A job is skipped when its result.json already exists with matching settings,
so the script can be stopped (Ctrl+C) and restarted at any time; runs done
earlier by hand (pilots, tuning) with identical settings are reused.

Order: experiments as listed in the config (E4 first, because H2 depends on it),
then seed, then strategy, so every finished seed of an experiment is a
complete paired set of strategies.

    python run_experiments.py --config configs/main_matrix.json --dry-run
    python run_experiments.py --config configs/main_matrix.json
    python run_experiments.py --config configs/main_matrix.json --only E4
    python run_experiments.py --config configs/tuning.json          # augmentation tuning grid
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from sca.runs import config_matches, load_result, run_name

EST_MINUTES = {"none": 8.5, "aug": 14.0}       # measured on the GTX 1650 Ti (Day 2)


def resolve(value, cfg):
    return cfg[value] if isinstance(value, str) else value


def _aug_values(exp: dict, cfg: dict, strategy: str) -> list[tuple]:
    """(delta_aug, sigma_aug) pairs for a strategy.

    By default the single values from the config are used. An experiment may
    instead list "delta_aug_values" / "sigma_aug_values" (used by the tuning grid).
    """
    deltas = exp.get("delta_aug_values", [cfg.get("delta_aug")])
    sigmas = exp.get("sigma_aug_values", [cfg.get("sigma_aug")])
    if strategy == "none":
        return [(0, 0.0)]
    if strategy == "shift":
        return [(d, 0.0) for d in deltas]
    if strategy == "noise":
        return [(0, s) for s in sigmas]
    return [(d, s) for d in deltas for s in sigmas]        # combined


def build_jobs(cfg: dict, only=None, seeds=None) -> list[dict]:
    jobs = []
    for exp in cfg["experiments"]:
        if only and exp["id"] not in only:
            continue
        desync, noise = int(resolve(exp["desync"], cfg)), float(resolve(exp["noise"], cfg))
        exp_seeds = exp.get("seeds", cfg["seeds"])
        for seed in (seeds if seeds is not None else exp_seeds):
            for strategy in exp["strategies"]:
                for d_aug, s_aug in _aug_values(exp, cfg, strategy):
                    if d_aug is None or s_aug is None:
                        sys.exit("delta_aug / sigma_aug are not set in the config. "
                                 "Run tools/select_aug.py --write first.")
                    expected = dict(cfg["train_args"], desync=desync, noise=noise, aug=strategy,
                                    delta_aug=int(d_aug), sigma_aug=float(s_aug), seed=seed)
                    jobs.append({"exp": exp["id"], "strategy": strategy, "seed": seed,
                                 "name": run_name(desync, noise, strategy, d_aug, s_aug, seed),
                                 "expected": expected})
    return jobs


def train_command(cfg: dict, job: dict) -> list[str]:
    e = job["expected"]
    cmd = [sys.executable, "-u", "train.py", "--data", cfg["data"], "--out", cfg["results"],
           "--name", job["name"]]
    flags = {"model": "--model", "leakage_model": "--leakage-model", "n_profiling": "--n-profiling",
             "n_val": "--n-val", "n_attack": "--n-attack", "budget": "--budget", "epochs": "--epochs",
             "batch_size": "--batch-size", "lr": "--lr", "hiding_seed": "--hiding-seed",
             "aug_ratio": "--aug-ratio", "desync": "--desync", "noise": "--noise", "aug": "--aug",
             "delta_aug": "--delta-aug", "sigma_aug": "--sigma-aug", "seed": "--seed"}
    for key, flag in flags.items():
        cmd += [flag, str(e[key])]
    return cmd + list(cfg.get("extra_flags", []))


def status(cfg: dict, job: dict) -> tuple[str, list[str]]:
    result = load_result(Path(cfg["results"]) / job["name"])
    if result is None:
        return "todo", []
    ok, diffs = config_matches(result, job["expected"])
    return ("done", []) if ok else ("conflict", diffs)


def run_job(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", env=env)
        try:
            for line in proc.stdout:
                print("    " + line, end="")
                log.write(line)
            return proc.wait()
        except KeyboardInterrupt:
            proc.kill()
            raise


def main():
    if hasattr(sys.stdout, "reconfigure"):          # safe printing on Windows consoles
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/main_matrix.json")
    p.add_argument("--only", nargs="+", help="experiment ids to run, e.g. E4 E2")
    p.add_argument("--seeds", type=int, nargs="+", help="override the seeds in the config")
    p.add_argument("--dry-run", action="store_true", help="show the plan and exit")
    p.add_argument("--stop-on-error", action="store_true")
    a = p.parse_args()

    cfg = json.loads(Path(a.config).read_text())
    jobs = build_jobs(cfg, a.only, a.seeds)
    states = [status(cfg, j) for j in jobs]

    todo = [j for j, (s, _) in zip(jobs, states) if s == "todo"]
    est = sum(EST_MINUTES["none" if j["strategy"] == "none" else "aug"] for j in todo)
    print(f"Plan: {len(jobs)} runs | done {sum(s == 'done' for s, _ in states)} | "
          f"to run {len(todo)} | conflicts {sum(s == 'conflict' for s, _ in states)} | "
          f"estimated {est / 60:.1f} h")
    print(f"delta_hid={cfg['delta_hid']} sigma_hid={cfg['sigma_hid']} | "
          f"delta_aug={cfg['delta_aug']} sigma_aug={cfg['sigma_aug']}")
    for j, (s, diffs) in zip(jobs, states):
        print(f"  [{s:>8}] {j['exp']} seed {j['seed']} {j['strategy']:<9} {j['name']}")
        for d in diffs:
            print(f"             ! {d}")
    if any(s == "conflict" for s, _ in states):
        print("\nConflicting runs are skipped. Move or delete those folders to rerun them.")
    if a.dry_run or not todo:
        return

    log_file = Path(cfg["results"]) / "runner_log.jsonl"
    durations, failed = [], []
    for i, job in enumerate(todo, 1):
        left = len(todo) - i + 1
        eta = ""
        if durations:
            remaining = sum(durations) / len(durations) * left
            eta = f" | ETA ~{(datetime.now() + timedelta(seconds=remaining)):%H:%M}"
        print(f"\n=== [{i}/{len(todo)}] {job['exp']} seed {job['seed']} {job['strategy']} "
              f"-> {job['name']}{eta}", flush=True)
        t0 = time.time()
        code = run_job(train_command(cfg, job), Path(cfg["results"]) / job["name"] / "train_log.txt")
        dt = time.time() - t0
        durations.append(dt)
        entry = {"time": datetime.now().isoformat(timespec="seconds"), "run": job["name"],
                 "exp": job["exp"], "returncode": code, "minutes": round(dt / 60, 1)}
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        if code != 0:
            failed.append(job["name"])
            print(f"!!! {job['name']} failed with exit code {code}")
            if a.stop_on_error:
                break

    print(f"\nFinished. Failed runs: {failed or 'none'}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Run the same command again to resume.")
