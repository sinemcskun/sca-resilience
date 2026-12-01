"""Build the submission archive: source code, configs, tests and evidence.

Included:  *.py, configs, tests, README.md, requirements.txt, .gitignore and,
           under results/, every result.json, GE curve (.npy), plot (.png),
           training log, runner log and the summary files.
Excluded:  the ASCADr dataset (data/, downloadable, ~0.5 GB), the virtual
           environment, caches and, unless --include-models, model weights.

    python tools/package_submission.py --name CENG585_Sinem_Coskun_265102106
"""
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_GLOBS = ["*.py", "README.md", "requirements.txt", ".gitignore",
              "sca/*.py", "tools/*.py", "tests/*.py", "configs/*.json"]
RESULT_SUFFIXES = {".json", ".npy", ".npz", ".png", ".txt", ".md", ".csv", ".jsonl"}


def collect(include_models: bool) -> list[Path]:
    files = set()
    for pattern in CODE_GLOBS:
        files.update(ROOT.glob(pattern))
    results = ROOT / "results"
    if results.exists():
        for f in results.rglob("*"):
            if f.is_file() and (f.suffix in RESULT_SUFFIXES or (include_models and f.suffix == ".pt")):
                files.add(f)
    return sorted(f for f in files if "__pycache__" not in f.parts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="sca-resilience-submission")
    p.add_argument("--out", default="submission")
    p.add_argument("--include-models", action="store_true", help="also add model.pt files")
    a = p.parse_args()

    files = collect(a.include_models)
    out_dir = ROOT / a.out
    out_dir.mkdir(exist_ok=True)
    archive = out_dir / f"{a.name}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, Path(a.name) / f.relative_to(ROOT))
    n_results = sum(1 for f in files if "results" in f.relative_to(ROOT).parts)
    print(f"Wrote {archive} | {len(files)} files ({n_results} under results/) | "
          f"{archive.stat().st_size / 2**20:.1f} MB")
    if not (ROOT / "results" / "summary" / "summary.md").exists():
        print("Warning: results/summary/summary.md not found; run tools/aggregate.py first.")


if __name__ == "__main__":
    main()
