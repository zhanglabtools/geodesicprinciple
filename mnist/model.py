"""MNIST 模型：输入映射、五个等维 block、分类器。"""


from __future__ import annotations
import torch
from torch import Tensor, nn
from torch.nn import functional as F

ARCHITECTURES = ("plain", "resnet")


class ResidualBranch(nn.Module):
    """v_i(x) = W2 ReLU(W1 ReLU(x)), matching Eq. (13) in the paper."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Linear(width, width, bias=False),
            nn.ReLU(inplace=False),
            nn.Linear(width, width, bias=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class TransportBlock(nn.Module):
    """Residual block x + v_i(x), or its plain counterpart v_i(x)."""

    def __init__(self, width: int, residual: bool) -> None:
        super().__init__()
        self.branch = ResidualBranch(width)
        self.residual = residual

    def forward(self, x: Tensor) -> Tensor:
        displacement = self.branch(x)
        return x + displacement if self.residual else displacement


class GeodesicMLP(nn.Module):
    """784 -> width -> equal-dimensional transport blocks -> 10 classifier."""

    def __init__(
        self,
        width: int = 1000,
        blocks: int = 5,
        architecture: str = "resnet",
    ) -> None:
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Unknown architecture: {architecture}")
        if blocks < 1:
            raise ValueError("blocks must be at least 1")

        self.width = width
        self.block_count = blocks
        self.architecture = architecture
        self.input_projection = nn.Linear(28 * 28, width, bias=False)
        self.blocks = nn.ModuleList(
            TransportBlock(width, residual=architecture == "resnet")
            for _ in range(blocks)
        )
        self.classifier = nn.Linear(width, 10, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Use variance-preserving initialization for the deep ReLU paths.

        PyTorch's default Linear initialization is too small for the ten
        Linear transformations in the five-block plain network. Repeated
        ReLUs then attenuate both activations and task gradients, allowing an
        adaptive L2 optimizer to drive all weights to zero.
        """
        nn.init.kaiming_normal_(
            self.input_projection.weight, mode="fan_in", nonlinearity="relu"
        )
        for block in self.blocks:
            branch_linears: list[nn.Linear] = []
            for module in block.branch.modules():
                if isinstance(module, nn.Linear):
                    nn.init.kaiming_normal_(
                        module.weight, mode="fan_in", nonlinearity="relu"
                    )
                    branch_linears.append(module)
            if self.architecture == "resnet":
                # A residual increment discretizes h*v with h=1/n. Scaling
                # only the outer map keeps the branch trainable while making
                # the initial flow close to the identity.
                with torch.no_grad():
                    branch_linears[-1].weight.mul_(1.0 / self.block_count)
        nn.init.xavier_normal_(self.classifier.weight)

    def forward(
        self, images: Tensor, return_trajectory: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        x = images.flatten(start_dim=1)
        x = F.relu(self.input_projection(x))
        states = [x] if return_trajectory else None

        for block in self.blocks:
            x = block(x)
            if states is not None:
                states.append(x)

        logits = self.classifier(x)
        if states is None:
            return logits
        return logits, torch.stack(states, dim=1)
