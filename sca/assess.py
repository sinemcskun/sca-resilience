"""Turn finished attack runs into a security assessment of one configuration.

An "attacker profile" is a training strategy (standard, shift-aware,
noise-aware, combined). For each profile the tool reports whether the key was
recovered within the trace budget, across seeds, and gives the configuration an
overall verdict based on the strongest profile (the most capable attacker).
"""
from dataclasses import dataclass

import numpy as np

from .runs import outcome_key, run_name

PROFILES = {
    "none": "Standard attacker (no augmentation)",
    "shift": "Shift-aware attacker",
    "noise": "Noise-aware attacker",
    "combined": "Combined-augmentation attacker",
}


@dataclass
class ProfileResult:
    strategy: str
    label: str
    seeds: dict            # seed -> {"n", "ge", "curve"}

    @property
    def recovered_seeds(self) -> int:
        return sum(r["n"] is not None for r in self.seeds.values())

    @property
    def any_recovered(self) -> bool:
        return self.recovered_seeds > 0

    @property
    def best(self) -> dict:
        return min(self.seeds.values(), key=lambda r: outcome_key(r["n"], r["ge"]))

    @property
    def median(self) -> dict:
        ordered = sorted(self.seeds.values(), key=lambda r: outcome_key(r["n"], r["ge"]))
        return ordered[(len(ordered) - 1) // 2]

    def recovered_ns(self) -> list:
        return [r["n"] for r in self.seeds.values() if r["n"] is not None]


def classify(profiles: list[ProfileResult], budget: int) -> tuple[str, str]:
    """Overall verdict from the strongest attacker profile.

    WEAK     : some attacker recovers the key in every seed.
    MODERATE : some attacker recovers the key in at least one seed.
    RESISTANT: no attacker recovers the key within the budget in any seed.
    """
    recovering = [p for p in profiles if p.any_recovered]
    if not recovering:
        return "RESISTANT", (f"No evaluated attacker recovered the key within {budget} traces "
                             "in any seed.")
    strongest = min((p for p in recovering),
                    key=lambda p: outcome_key(p.best["n"], p.best["ge"]))
    all_seeds = all(p.recovered_seeds == len(p.seeds) for p in recovering if p is strongest)
    ns = strongest.recovered_ns()
    span = f"{min(ns)}-{max(ns)}" if len(ns) > 1 else f"{ns[0]}"
    if all_seeds:
        return "WEAK", (f"The {strongest.label.lower()} recovered the key in every seed "
                        f"({span} traces). Hiding does not stop an augmentation-aware attacker here.")
    return "MODERATE", (f"The {strongest.label.lower()} recovered the key in "
                        f"{strongest.recovered_seeds}/{len(strongest.seeds)} seeds ({span} traces); "
                        "recovery is inconsistent across training runs.")


def recommendation(profiles: dict, verdict: str) -> str:
    by = {p.strategy: p for p in profiles}
    shift = by.get("shift")
    noise = by.get("noise")
    if verdict == "RESISTANT":
        return ("Within the evaluated budget and attacker set the configuration resists key "
                "recovery. This is not a security proof: stronger attacks, more traces or other "
                "leakage models may still succeed.")
    tips = []
    if shift and shift.any_recovered and noise and not noise.any_recovered:
        tips.append("the desynchronization is defeated by shift augmentation while the noise "
                    "resists noise augmentation, so increasing the noise level is the more "
                    "promising direction")
    elif noise and noise.any_recovered and shift and not shift.any_recovered:
        tips.append("the noise is defeated while the desynchronization resists, so increasing "
                    "the desynchronization range is the more promising direction")
    tip = tips[0] if tips else ("augmentation-aware attackers defeat the current hiding levels, "
                                "so both countermeasure strengths should be increased")
    return f"To raise attacker effort, note that {tip}. Combining with masking-level changes is out of scope here."


def describe_profile(p: ProfileResult, budget: int) -> str:
    if not p.any_recovered:
        ges = [r["ge"] for r in p.seeds.values()]
        return (f"did not recover the key within {budget} traces in any of {len(p.seeds)} seeds "
                f"(GE {min(ges):.1f}-{max(ges):.1f})")
    ns = p.recovered_ns()
    span = f"{min(ns)}-{max(ns)}" if len(ns) > 1 else f"{ns[0]}"
    tail = (f" (median {p.median['n']})" if p.median["n"] is not None
            else f"; the other {len(p.seeds) - p.recovered_seeds} did not recover")
    return (f"recovered the key in {p.recovered_seeds}/{len(p.seeds)} seeds, "
            f"{span} attack traces{tail}")
