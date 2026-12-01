"""Create a small synthetic file with the same layout as ascad-variable.h5.

Used only to test the pipeline end to end before (or without) the real data.
Leakage: Hamming weight of the unmasked S-box output at sample 1070 plus
Gaussian noise, so a working pipeline must drive GE to 1 quickly. The mask
rout also leaks at sample 200 so that tools/snr_check.py has a second peak.

    python tools/make_synthetic_ascad.py --out data/synthetic.h5
"""
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sca.aes import SBOX, HW  # noqa: E402

META = np.dtype([("plaintext", np.uint8, (16,)), ("key", np.uint8, (16,)),
                 ("masks", np.uint8, (16,))])


def make_group(f, name, n, rng, fixed_key=None, n_samples=1400, noise=2.0):
    pt = rng.integers(0, 256, (n, 16), dtype=np.uint8)
    key = (np.tile(fixed_key, (n, 1)) if fixed_key is not None
           else rng.integers(0, 256, (n, 16), dtype=np.uint8))
    v = SBOX[pt[:, 2] ^ key[:, 2]]
    traces = rng.normal(0, noise, (n, n_samples))
    masks = rng.integers(0, 256, (n, 16), dtype=np.uint8)
    traces[:, 1070] += HW[v]
    traces[:, 200] += HW[masks[:, 15]]          # rout leaks (only used by the SNR check)
    meta = np.zeros(n, dtype=META)
    meta["plaintext"], meta["key"], meta["masks"] = pt, key, masks
    g = f.create_group(name)
    g["traces"] = np.clip(np.round(traces * 10), -128, 127).astype(np.int8)
    g["labels"] = v
    g["metadata"] = meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic.h5")
    p.add_argument("--n-profiling", type=int, default=20_000)
    p.add_argument("--n-attack", type=int, default=10_000)
    a = p.parse_args()
    rng = np.random.default_rng(0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(a.out, "w") as f:
        make_group(f, "Profiling_traces", a.n_profiling, rng)
        make_group(f, "Attack_traces", a.n_attack, rng,
                   fixed_key=rng.integers(0, 256, 16, dtype=np.uint8))
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
