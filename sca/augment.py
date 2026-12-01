"""Training-time data augmentation, applied on the GPU per batch.

Modes (Li and Perin, 2024, Sect. 4.2):
  none     : no augmentation
  shift    : random shift s ~ N(0, delta_aug/3), rounded, clipped to [-delta_aug, delta_aug]
  noise    : additive Gaussian noise N(0, sigma_aug^2)
  combined : shift, then noise, on the same trace

Augmentation acts on raw-scale traces (same units as the hiding parameters)
and only on the training data; validation and attack traces are never
augmented. As in the reference study, augmented copies are generated anew in
every epoch and added to the original traces (see `epoch_indices`).
"""
import torch

MODES = ("none", "shift", "noise", "combined")


class Augmenter:
    def __init__(self, mode: str = "none", delta_aug: int = 0, sigma_aug: float = 0.0):
        if mode not in MODES:
            raise ValueError(f"Unknown augmentation mode '{mode}'. Choose from {MODES}.")
        if mode in ("shift", "combined") and delta_aug <= 0:
            raise ValueError("shift/combined augmentation needs delta_aug > 0")
        if mode in ("noise", "combined") and sigma_aug <= 0:
            raise ValueError("noise/combined augmentation needs sigma_aug > 0")
        self.mode, self.delta_aug, self.sigma_aug = mode, delta_aug, sigma_aug

    @property
    def active(self) -> bool:
        return self.mode != "none"

    def shift(self, x: torch.Tensor, generator=None) -> torch.Tensor:
        n, length = x.shape
        s = torch.randn(n, device=x.device, generator=generator) * (self.delta_aug / 3)
        s = s.round().clamp(-self.delta_aug, self.delta_aug).long()
        idx = (torch.arange(length, device=x.device)[None, :] - s[:, None]) % length
        return x.gather(1, idx)

    def noise(self, x: torch.Tensor, generator=None) -> torch.Tensor:
        return x + torch.randn(x.shape, device=x.device, generator=generator) * self.sigma_aug

    def __call__(self, x: torch.Tensor, generator=None) -> torch.Tensor:
        if self.mode in ("shift", "combined"):
            x = self.shift(x, generator)
        if self.mode in ("noise", "combined"):
            x = self.noise(x, generator)
        return x


def epoch_indices(n: int, n_aug: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Shuffled indices for one epoch: all n originals plus n_aug random copies.

    Returns (indices, is_augmented). Copies are drawn with replacement from the
    profiling set and flagged so that only they are augmented.
    """
    idx = torch.arange(n, device=device)
    flag = torch.zeros(n, dtype=torch.bool, device=device)
    if n_aug > 0:
        idx = torch.cat([idx, torch.randint(0, n, (n_aug,), device=device)])
        flag = torch.cat([flag, torch.ones(n_aug, dtype=torch.bool, device=device)])
    perm = torch.randperm(len(idx), device=device)
    return idx[perm], flag[perm]
