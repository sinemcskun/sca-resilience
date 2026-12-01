"""Tests for the assessment verdict logic."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sca.assess import PROFILES, ProfileResult, classify  # noqa: E402


def prof(strategy, seeds):
    return ProfileResult(strategy, PROFILES[strategy], seeds)


def rec(n): return {"n": n, "ge": 1.0, "curve": None}
def miss(ge): return {"n": None, "ge": ge, "curve": None}


def test_weak_when_an_attacker_recovers_every_seed():
    profiles = [prof("none", {0: miss(8.0), 1: rec(2299), 2: miss(2.0)}),
                prof("combined", {0: rec(1214), 1: rec(1458), 2: rec(926)})]
    verdict, reason = classify(profiles, 3000)
    assert verdict == "WEAK" and "926" in reason


def test_moderate_when_recovery_is_partial():
    profiles = [prof("none", {0: miss(8.0), 1: rec(2299), 2: miss(2.0)})]
    verdict, _ = classify(profiles, 3000)
    assert verdict == "MODERATE"


def test_resistant_when_no_attacker_recovers():
    profiles = [prof("none", {0: miss(5.0), 1: miss(6.0)}),
                prof("noise", {0: miss(2.4), 1: miss(1.4)})]
    verdict, _ = classify(profiles, 3000)
    assert verdict == "RESISTANT"


def test_strongest_profile_drives_the_verdict():
    # standard fully recovers but slowly; combined recovers fewer traces -> it is the strongest
    profiles = [prof("none", {0: rec(2900), 1: rec(2800)}),
                prof("combined", {0: rec(950), 1: rec(1000)})]
    verdict, reason = classify(profiles, 3000)
    assert verdict == "WEAK" and "combined" in reason.lower()
