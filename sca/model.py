"""Model definitions.

`cnn` is the fixed architecture used for all experiments. It follows the
common profiling-SCA design (small convolution blocks with batch norm and
average pooling, then dense layers), with filter counts, kernel sizes,
activation and dense widths inside the search space of Li and Perin (2024,
Table 1). Once Day 1 confirms it recovers the key on clean ASCADr, freeze it.

`mlp` is only a debugging aid: if the MLP recovers the key on clean traces but
the CNN does not, the problem is the architecture or optimiser, not the data.
"""
import torch
from torch import nn


def _conv_block(c_in, c_out, kernel, pool):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel_size=kernel, padding=kernel // 2),
        nn.BatchNorm1d(c_out),
        nn.SELU(),
        nn.AvgPool1d(pool),
    )


class CNN(nn.Module):
    def __init__(self, n_samples: int = 1400, n_classes: int = 256):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(1, 8, kernel=20, pool=5),
            _conv_block(8, 16, kernel=10, pool=5),
            _conv_block(16, 32, kernel=5, pool=4),
        )
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, 1, n_samples)).numel()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_flat, 200), nn.SELU(),
            nn.Linear(200, 200), nn.SELU(),
            nn.Linear(200, n_classes),
        )

    def forward(self, x):                 # x: (B, n_samples)
        return self.classifier(self.features(x.unsqueeze(1)))


class MLP(nn.Module):
    def __init__(self, n_samples: int = 1400, n_classes: int = 256):
        super().__init__()
        layers, width = [], n_samples
        for _ in range(4):
            layers += [nn.Linear(width, 200), nn.SELU()]
            width = 200
        self.net = nn.Sequential(*layers, nn.Linear(width, n_classes))

    def forward(self, x):
        return self.net(x)


def build_model(name: str, n_samples: int, n_classes: int) -> nn.Module:
    models = {"cnn": CNN, "mlp": MLP}
    if name not in models:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(models)}.")
    return models[name](n_samples, n_classes)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
