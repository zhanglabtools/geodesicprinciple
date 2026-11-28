"""Paper Table 1 / Eq. (34): five equal-dimensional blocks per stage.

BN placement and the transition branch are reproduction choices (see README).
The observation points are stage input and outputs of its five complete blocks.
"""
from dataclasses import asdict, dataclass
from typing import Callable

import torch
from torch import nn


@dataclass
class ModelConfig:
    kind: str = "resnet"
    channels: tuple[int, ...] = (64, 128, 256, 512)
    blocks_per_stage: int = 5
    normalization: str = "batchnorm"
    num_classes: int = 10

    def __post_init__(self):
        self.channels = tuple(self.channels)
        if self.kind not in {"resnet", "plain"}:
            raise ValueError("kind must be resnet or plain")
        if len(self.channels) != 4 or min(self.channels) < 1:
            raise ValueError("K=4 requires four positive channel counts")
        if self.blocks_per_stage < 1:
            raise ValueError("blocks_per_stage must be positive")
        if self.normalization not in {"batchnorm", "none"}:
            raise ValueError("normalization must be batchnorm or none")

    def to_dict(self):
        return asdict(self)


def norm(channels, mode):
    return nn.BatchNorm2d(channels) if mode == "batchnorm" else nn.Identity()


class Block(nn.Module):
    """x + Conv(ReLU(BN(Conv(ReLU(BN(x)))))); no post-add ReLU.

    PlainNet removes the skip addition, preserving the residual branch.
    Strided blocks are P_k transitions and are never measured as trajectory steps.
    """

    def __init__(self, c_in, c_out, normalization, residual, stride=1):
        super().__init__()
        self.residual = residual
        self.bn1 = norm(c_in, normalization)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn2 = norm(c_out, normalization)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        # Keep the same parameter layout for paired initialization and checkpoints.
        self.shortcut = (nn.Identity() if c_in == c_out and stride == 1 else
                         nn.Conv2d(c_in, c_out, 1, stride, bias=False))

    def forward(self, x):
        z = self.conv1(torch.relu(self.bn1(x)))
        z = self.conv2(torch.relu(self.bn2(z)))
        return z + self.shortcut(x) if self.residual else z


class GeodesicNet(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        c = config.channels
        residual = config.kind == "resnet"
        self.stem = nn.Conv2d(3, c[0], 3, padding=1, bias=False)
        self.transitions = nn.ModuleList([
            Block(c[i], c[i + 1], config.normalization, residual, stride=2)
            for i in range(3)
        ])
        self.stages = nn.ModuleList([
            nn.ModuleList([Block(ch, ch, config.normalization, residual)
                           for _ in range(config.blocks_per_stage)]) for ch in c
        ])
        self.final_norm = norm(c[-1], config.normalization)
        self.classifier = nn.Linear(c[-1], config.num_classes)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0, 0.01)
            nn.init.zeros_(module.bias)

    @property
    def stage_shapes(self):
        return [(c, 32 // 2**i, 32 // 2**i) for i, c in enumerate(self.config.channels)]

    def forward(self, x, observer: Callable | None = None):
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 32, 32):
            raise ValueError("Expected CIFAR input [batch, 3, 32, 32]")
        x = self.stem(x)
        for k, blocks in enumerate(self.stages):
            if k:
                x = self.transitions[k - 1](x)
            points = [x] if observer is not None else None
            for block in blocks:
                x = block(x)
                if points is not None:
                    points.append(x)
            if observer is not None:
                observer(k, points)
        x = torch.relu(self.final_norm(x)).mean(dim=(2, 3))
        return self.classifier(x)


def optimizer_groups(model, gamma, convention="paper_l2"):
    """gamma*sum ||W||^2 has gradient 2*gamma*W, hence SGD decay=2*gamma.

    Only Conv/Linear weight tensors are penalized; no BN affine or bias terms.
    """
    if gamma < 0 or convention not in {"paper_l2", "weight_decay"}:
        raise ValueError("Invalid regularization settings")
    decay = 2 * gamma if convention == "paper_l2" else gamma
    matrices, other = [], []
    for parameter in model.parameters():
        (matrices if parameter.ndim >= 2 else other).append(parameter)
    return [{"params": matrices, "weight_decay": decay},
            {"params": other, "weight_decay": 0.0}]
