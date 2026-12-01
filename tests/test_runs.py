"""Tests for run naming, the two-stage outcome rule and runner job planning."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_experiments import build_jobs  # noqa: E402
from sca.runs import config_matches, outcome_key, run_name  # noqa: E402


def test_run_names_match_day2_convention():
    assert run_name(100, 0, "none", seed=0) == "d100_s0_none_seed0"
    assert run_name(100, 0.0, "shift", 50, 0, 0) == "d100_s0_shift_da50_seed0"
    assert run_name(0, 3.0, "noise", 0, 0.5, 0) == "d0_s3_noise_sa0.5_seed0"
    assert run_name(100, 2, "combined", 50, 1.0, 2) == "d100_s2_combined_da50_sa1_seed2"


def test_two_stage_rule():
    recovered_fast, recovered_slow = outcome_key(200, 1.0), outcome_key(2500, 1.0)
    near, far = outcome_key(None, 2.4), outcome_key(None, 120.5)
    assert recovered_fast < recovered_slow < near < far


def test_config_matching_detects_differences():
    result = {"config": {"epochs": 100, "lr": 0.001, "aug": "shift", "delta_aug": 50}}
    assert config_matches(result, {"epochs": 100, "lr": 1e-3, "aug": "shift", "delta_aug": 50})[0]
    ok, diffs = config_matches(result, {"epochs": 50, "aug": "shift"})
    assert not ok and "epochs" in diffs[0]


def test_matrix_plan_has_27_runs_in_priority_order():
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/main_matrix.json").read_text())
    cfg["delta_aug"], cfg["sigma_aug"] = 50, 0.5
    jobs = build_jobs(cfg)
    assert len(jobs) == 27
    assert [j["exp"] for j in jobs[:12]] == ["E4"] * 12
    assert jobs[3]["name"] == "d100_s2_combined_da50_sa0.5_seed0"


def test_tuning_grid_matches_the_runs_done_by_hand():
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/tuning.json").read_text())
    names = [j["name"] for j in build_jobs(cfg)]
    assert names == ["d100_s0_none_seed0", "d100_s0_shift_da25_seed0", "d100_s0_shift_da50_seed0",
                     "d100_s0_shift_da100_seed0", "d0_s2_none_seed0", "d0_s2_noise_sa0.5_seed0",
                     "d0_s2_noise_sa1_seed0", "d0_s2_noise_sa2_seed0", "d0_s2_noise_sa3_seed0"]
