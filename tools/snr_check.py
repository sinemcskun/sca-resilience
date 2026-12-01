"""SNR sanity check for the trace-transformation pipeline (Day 2).

Computes the SNR of the masked S-box output and of its mask on raw profiling
traces, for several Gaussian-noise levels, and compares the trend with
Li and Perin (2024, Table 2): on ASCADr the masked S-box output peaks at
about 1.52 without noise and drops to about 1.21 / 0.79 / 0.51 for sigma
1 / 2 / 3. Matching the trend (not the exact numbers) validates that noise
is injected in the same raw scale as in the reference study.

ASCAD stores masks as (r[3..16], rin, rout) (16 bytes) or (r[1..16], rin, rout)
(18 bytes); the trimmed window contains the pairs (sbox ^ rout, rout) and
(sbox ^ r[3], r[3]) (Benadjila et al., 2020). Both pairs are reported.

    python tools/snr_check.py --data data/ascad-variable.h5
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sca.data import intermediate, load_ascadr  # noqa: E402
from sca.hiding import apply_desync, apply_noise  # noqa: E402
from sca.metrics import snr  # noqa: E402

REFERENCE_TABLE2 = {0: 1.52, 1: 1.21, 2: 0.79, 3: 0.51, 4: 0.38, 5: 0.30, 6: 0.25}


def intermediates(split):
    z = intermediate(split.plaintext, split.key)
    out = {"sbox (unmasked)": z}
    m = split.masks
    if m is None:
        return out
    if m.shape[1] == 16:
        r3, rout = m[:, 0], m[:, 15]
    elif m.shape[1] == 18:
        r3, rout = m[:, 2], m[:, 17]
    else:
        print(f"Unexpected mask array width {m.shape[1]}; only the unmasked SNR is reported.")
        return out
    out.update({"sbox ^ rout": z ^ rout, "rout": rout, "sbox ^ r3": z ^ r3, "r3": r3})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--n", type=int, default=50_000, help="profiling traces used for SNR")
    p.add_argument("--sigmas", type=float, nargs="+", default=[0, 1, 2, 3, 4, 5, 6])
    p.add_argument("--desync", type=int, default=0, help="optional desync before SNR")
    p.add_argument("--out", default="results/snr")
    a = p.parse_args()

    ds = load_ascadr(a.data, n_profiling=a.n, n_val=1, n_attack=1)
    split = ds.profiling
    if split.masks is not None:
        print(f"Mask array width: {split.masks.shape[1]}")
    values = intermediates(split)
    rng = np.random.default_rng(0)
    x0 = apply_desync(split.x, a.desync, rng)

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for sigma in a.sigmas:
        x = apply_noise(x0, sigma, np.random.default_rng(1))
        curves = {name: snr(x, v) for name, v in values.items()}
        rows.append((sigma, {k: float(c.max()) for k, c in curves.items()}))
        if sigma == a.sigmas[0]:
            fig, ax = plt.subplots(figsize=(10, 4))
            for name, c in curves.items():
                ax.plot(c, label=name, lw=0.9)
            ax.set(xlabel="sample", ylabel="SNR",
                   title=f"SNR, desync={a.desync}, sigma={sigma}")
            ax.legend()
            fig.tight_layout()
            fig.savefig(out_dir / f"snr_desync{a.desync}_sigma{sigma:g}.png", dpi=130)

    names = list(rows[0][1])
    header = f"{'sigma':>6} | " + " | ".join(f"{n:>15}" for n in names) + " | Li&Perin T2"
    print("\nMaximum SNR per intermediate value")
    print(header)
    print("-" * len(header))
    for sigma, vals in rows:
        ref = REFERENCE_TABLE2.get(int(sigma)) if float(sigma).is_integer() else None
        print(f"{sigma:>6g} | " + " | ".join(f"{vals[n]:>15.3f}" for n in names)
              + f" | {ref if ref is not None else '-':>10}")
    print(f"\nPlot saved to {out_dir}")


if __name__ == "__main__":
    main()
