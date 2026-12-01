# SCA-Resilience

A reproducible security testing tool for deep-learning-based profiling side-channel
attacks under emulated hiding countermeasures.

The tool measures how much attacker effort (attack traces needed to recover a key
byte) software-emulated **desynchronization**, **Gaussian noise** and their
**combination** add to a masked AES implementation, and how training-time **data
augmentation** (shift, noise, combined) changes that effort. It builds on the
methodology of Li and Perin (2024) and uses the public ASCADr dataset.

*CENG 585 Computer Systems Security, Term Project, Track 2 (Develop / Implement a
Security Tool).*

---

## What the tool does

1. Loads ASCADr (masked AES on an 8-bit ATmega, measured power traces) and checks
   every stored label against `S-box(p XOR k)`.
2. Emulates hiding countermeasures on the measured traces (all splits).
3. Trains a fixed CNN profiling attack, optionally with on-the-fly augmentation
   (training data only).
4. Evaluates key recovery with guessing entropy (GE) on a held-out attack set.
5. Runs a whole experiment matrix from a config file (resumable), selects
   augmentation parameters on validation data, and aggregates the results into
   tables, hypothesis checks and plots.

## Threat model (summary)

- **Asset:** the AES key byte processed by a first-order masked implementation.
- **Attacker:** profiling attacker with a clone device: labelled profiling traces
  to train a CNN, then a separate attack set from the target. The attacker knows
  the type of hiding countermeasure and may use matching augmentation.
- **Emulation:** masking is real (part of the dataset); desynchronization and noise
  are applied in software to measured traces. This approximates, but is not, a
  physical countermeasure implementation.
- **Out of scope:** signal alignment / filtering, cross-device portability,
  point-wise jitter, physical acquisition.
- **Security criterion:** key recovery = stable GE of 1 within a budget of 3,000
  attack traces. A configuration that is not recovered is reported as "not
  recovered within the evaluated budget", not as secure.

## Repository layout

```
assess.py                assess one configuration -> HTML security report (main entry point)
train.py                 one training + evaluation run (all options as CLI flags)
run_experiments.py       config-driven, resumable runner for experiment matrices
check_env.py             environment / GPU check
configs/
  main_matrix.json       E1-E4 x 3 seeds (27 runs), selected augmentation values
  tuning.json            augmentation tuning grid (seed 0)
sca/
  data.py                ASCADr loading, label check, standardization
  hiding.py              desynchronization + Gaussian-noise emulation
  augment.py             shift / noise / combined augmentation (GPU, per batch)
  model.py               fixed CNN (+ MLP used only for debugging)
  metrics.py             guessing entropy, N_GE=1, SNR
  evaluation.py          condition preparation and model re-evaluation
  runs.py                run naming, two-stage comparison rule, result loading
tools/
  snr_check.py           SNR validation of the emulation pipeline
  select_aug.py          augmentation parameter selection on validation data
  aggregate.py           tables, hypothesis checks and plots
  package_submission.py  builds the clean submission archive
  make_synthetic_ascad.py  synthetic ASCAD-format data for smoke tests
sca/assess.py              verdict logic for the assessment report
tests/                   unit tests (pytest)
```

## Installation

Tested with Python 3.13.5, PyTorch 2.14.1+cu126, NVIDIA GeForce GTX 1650 Ti
(4 GB), Windows, driver 595.97.

```bash
python -m venv .venv
.venv\Scripts\activate              # Linux/macOS: source .venv/bin/activate

# PyTorch with CUDA: take the command from https://pytorch.org/get-started/locally/
# The index URL must be download.pytorch.org, e.g. for CUDA 12.6:
pip install torch --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
python check_env.py                 # expect "CUDA available: True"
python -m pytest -q tests/          # 22 tests
```

To confirm the GPU architecture is supported:
`python -c "import torch; print(torch.cuda.get_arch_list())"` should list your
GPU (`sm_75` for the GTX 1650 Ti).

## Dataset

Download only `ascad-variable.h5` from the ASCAD repository
(<https://github.com/ANSSI-FR/ASCAD>, folder `ATMEGA_AES_v1/ATM_AES_v1_variable_key`,
see its README for the link) into `data/`. Do not download the raw traces or the
desync50/100 variants; desynchronization is applied by this tool.

```bash
python -c "import h5py; f=h5py.File('data/ascad-variable.h5','r'); [print(k, f[k]['traces'].shape) for k in f]"
# Attack_traces (100000, 1400) / Profiling_traces (200000, 1400)
```

Splits used: 200,000 profiling traces; the first 5,000 attack-group traces for
validation and the next 5,000 for the attack set (fixed key). Target: third key
byte (index 2), Identity leakage model.

## Assessing a configuration (main entry point)

`assess.py` is the tool's front door: given a protected trace set and an
optional emulated hiding condition, it attacks the configuration with several
attacker profiles (standard, shift-aware, noise-aware, combined), reusing any
matching trained runs and training only what is missing, and writes a
self-contained HTML security report with an overall verdict
(WEAK / MODERATE / RESISTANT), a per-attacker table across seeds, a key-rank
plot and a recommendation.

```bash
# Emulated combined condition on ASCADr (reuses the experiment runs):
python assess.py --data data/ascad-variable.h5 --desync 100 --noise 2 --open

# A real protected trace set, no emulation, standard attacker only:
python assess.py --data data/my_device.h5 --profiles none --seeds 0 --open
```

The verdict reflects the strongest attacker: WEAK if some attacker recovers the
key in every seed, MODERATE if only in some, RESISTANT if none do within the
budget. Reports are written to `results/assessments/`. Because the tool reads
any ASCAD-format trace set, a designer can assess traces measured from their own
device directly, without the software emulation used for the experiments here.

## Quick start

```bash
python train.py --data data/ascad-variable.h5 --data-on-gpu                     # clean baseline
python train.py --data data/ascad-variable.h5 --desync 100 --noise 2 \
                --aug combined --delta-aug 25 --sigma-aug 3 --data-on-gpu       # one E4 run
```

`--data-on-gpu` keeps the profiling traces (~1.1 GB) on the GPU; drop it on
out-of-memory errors. Each run writes to `results/<run name>/`.

## Reproducing all experiments

Measured on the GTX 1650 Ti: ~8.5 min per standard run, ~14 min per augmented run.

```bash
# 1. Validate the emulation pipeline (a few minutes)
python tools/snr_check.py --data data/ascad-variable.h5

# 2. Augmentation tuning grid, seed 0 (9 runs, ~1.8 h)
python run_experiments.py --config configs/tuning.json

# 3. Select augmentation values on VALIDATION data and store them in the main config
python tools/select_aug.py --write

# 4. Main matrix: E1-E4 x 3 seeds (27 runs; runs identical to tuning runs are reused)
python run_experiments.py --config configs/main_matrix.json --dry-run
python run_experiments.py --config configs/main_matrix.json

# 5. Tables, hypothesis checks and plots -> results/summary/
python tools/aggregate.py

# 6. Submission archive (code + configs + evidence, no dataset)
python tools/package_submission.py --name CENG585_Sinem_Coskun_265102106
```

The runner can be interrupted at any time; running the same command again resumes
it. A finished run is reused only if its stored settings match the config.

Model-selection runs of Day 1 (learning rate, CNN vs MLP), for completeness:

```bash
python train.py --data data/ascad-variable.h5 --epochs 50 --lr 5e-4 --name cnn_lr5e-4_e50 --data-on-gpu
python train.py --data data/ascad-variable.h5 --epochs 100 --lr 1e-3 --name cnn_lr1e-3_e100 --data-on-gpu
python train.py --data data/ascad-variable.h5 --epochs 50 --lr 5e-3 --name cnn_lr5e-3_e50 --data-on-gpu
python train.py --data data/ascad-variable.h5 --model mlp --epochs 50 --lr 1e-3 --name mlp_lr1e-3_e50 --data-on-gpu
```

## Outputs

Per run (`results/<run>/`): `result.json` (settings, validation and attack
outcome, training history), `attack_ge_curve.npy`, `val_ge_curve.npy`,
`summary.png`, `train_log.txt`, `standardizer.npz`, `model.pt`.

Summary (`results/summary/`): `summary.md`, `summary.csv`, `ge_curves.png`,
`outcomes.png`. SNR plots: `results/snr/`.

## Design decisions and assumptions

- **Fixed configuration** (selected on validation, Day 1): CNN with three
  convolution blocks (8/16/32 filters, kernels 20/10/5, batch norm, SELU, average
  pooling 5/5/4) and two dense layers of 200 units, 185,624 parameters; Adam,
  learning rate 1e-3, batch 400, 100 epochs. Values lie inside the search space of
  Li and Perin (2024, Table 1).
- **Hiding is a device property:** applied to profiling, validation and attack
  traces with a fixed hiding seed (12345), independent of the training seed.
- **Raw scale:** hiding and augmentation are applied to raw int8-scale traces;
  each batch is standardized afterwards with statistics fitted on the profiling
  traces. The SNR check confirms that noise is injected in the same scale as in
  the reference study.
- **Desynchronization** (assumption): shift `s ~ N(delta/2, delta/6)`, rounded and
  clipped to `[0, delta]`; circular. The mean follows Li and Perin (2024); the
  standard deviation is read from their Fig. 1. Augmentation shifts use
  `N(0, delta_aug/3)` clipped to `[-delta_aug, delta_aug]`.
- **Augmentation:** fresh augmented copies every epoch, added to the originals at
  50% of the profiling-set size (the reference study tested 10-100%).
- **Fair tuning:** shift is tuned on E2, noise on E3 (seed 0, validation only);
  E4 strategies reuse these values with no extra tuning, so combined augmentation
  receives no additional tuning budget. The noise grid extends to
  `sigma_hid + 1 = 3`, the upper bound used by Li and Perin (2024).
- **Two-stage comparison rule:** runs that reach stable GE = 1 beat runs that do
  not and are compared by the number of traces; otherwise GE at the budget is
  compared. Comparisons are paired by training seed.
- **Selection vs. reporting:** validation data is used for every selection;
  the attack set is used only for reported results.

## Results

**Pipeline validation (SNR, 50,000 profiling traces, maximum value).** The masked
S-box output `sbox XOR r[3]` and the mask `r[3]` match Li and Perin (2024,
Table 2); the unmasked S-box output has SNR 0.007 (no first-order leakage).

| sigma_hid | sbox XOR r3 (ours) | reference | r3 (ours) | reference |
| --- | --- | --- | --- | --- |
| 0 | 1.550 | 1.52 | 1.155 | 1.13 |
| 1 | 1.249 | 1.21 | 1.100 | 1.07 |
| 2 | 0.792 | 0.79 | 0.963 | 0.94 |
| 3 | 0.530 | 0.51 | 0.798 | 0.78 |

**Main matrix** (delta_hid = 100, sigma_hid = 2, delta_aug = 25, sigma_aug = 3;
attack set; 3 seeds). N = traces to stable GE = 1.

| Experiment | Training | Recovered | Median outcome | Range over seeds |
| --- | --- | --- | --- | --- |
| E1 clean | standard | 3/3 | N = 421 | 395-455 |
| E2 desync | standard | 3/3 | N = 1,315 | 1,036-1,528 |
| E2 desync | shift aug. | 3/3 | N = 609 | 317-617 |
| E3 noise | standard | 0/3 | GE 2.4 | GE 1.5-3.5 |
| E3 noise | noise aug. | 3/3 | N = 1,742 | 1,727-2,125 |
| E4 desync + noise | standard | 1/3 | GE 2.0 | N = 2,299 to GE 8.0 |
| E4 desync + noise | shift aug. | 3/3 | N = 1,067 | 941-1,176 |
| E4 desync + noise | noise aug. | 0/3 | GE 2.4 | GE 1.4-6.0 |
| E4 desync + noise | combined aug. | 3/3 | N = 1,214 | 926-1,458 |

- **H1 supported:** every hiding condition is worse than the clean baseline under
  standard training in 3/3 seeds.
- **Augmentation in single conditions:** shift (E2) and noise (E3) augmentation
  improve on standard training in 3/3 seeds; noise augmentation turns a
  non-recovered condition into a recovered one.
- **H2 not supported:** in E4, combined augmentation beats noise-only in 3/3 seeds
  but shift-only in only 1/3; their ranges overlap.
- **Observation:** noise augmentation, effective alone in E3, fails alone in E4
  (0/3), while shift augmentation alone succeeds (3/3): under the combined
  condition, misalignment is the obstacle augmentation must address first.
- **RQ3:** the benefit of augmentation over standard training is consistent across
  seeds; the combined vs. shift-only difference lies within seed variability.

## Limitations

- Hiding is emulated on measured traces (global circular shift, additive white
  noise); real random delays insert jitter at many points.
- One dataset, one fixed architecture, one hiding intensity per countermeasure,
  three training seeds: findings are stated as consistent or inconsistent across
  seeds, not as statistically significant.
- Augmentation values were tuned in single conditions; whether a different
  sigma_aug would let combined augmentation outperform shift-only in E4 is open.
  The best sigma_aug lies at the upper bound of the tested range.

## References

- H. Li and G. Perin, "A systematic study of data augmentation for protected AES
  implementations," *Journal of Cryptographic Engineering*, 14, 649-666, 2024.
  <https://doi.org/10.1007/s13389-024-00363-3>
- R. Benadjila et al., "Deep learning for side-channel analysis and introduction
  to ASCAD database," *Journal of Cryptographic Engineering*, 10, 163-188, 2020.
  <https://doi.org/10.1007/s13389-019-00220-8>
- ASCAD repository (ANSSI): <https://github.com/ANSSI-FR/ASCAD>
