"""MNIST：LSS、LSR、OTS 与原有能量诊断。"""


from __future__ import annotations
import math
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from model import GeodesicMLP


def weight_energy_terms(weight: Tensor, eps: float = 1e-30) -> dict[str, float]:
    """Evaluate the two terms in E(W) for a 2-D weight matrix.

    E(W) = ((pi - 1) / (2 pi)) ||W||_F^2
           + (1 / (2 pi)) ||W 1||_2^2.

    The all-ones vector is intentionally not normalized and has length equal
    to the input dimension of W, exactly as in the supplied formula.
    """
    if weight.ndim != 2:
        raise ValueError("weight must be a 2-D matrix")

    matrix = weight.detach().to(dtype=torch.float64)
    frobenius_norm_squared = matrix.square().sum()
    ones = torch.ones(matrix.shape[1], dtype=matrix.dtype, device=matrix.device)
    w_ones_norm_squared = (matrix @ ones).square().sum()

    frobenius_term = ((math.pi - 1.0) / (2.0 * math.pi)) * frobenius_norm_squared
    ones_term = (1.0 / (2.0 * math.pi)) * w_ones_norm_squared
    total_energy = frobenius_term + ones_term
    fro_value = frobenius_term.item()
    ones_value = ones_term.item()
    total_value = total_energy.item()
    ratio = ones_value / fro_value if fro_value > eps else 0.0
    fraction = ones_value / total_value if total_value > eps else 0.0
    return {
        "frobenius_norm_squared": frobenius_norm_squared.item(),
        "w_ones_norm_squared": w_ones_norm_squared.item(),
        "frobenius_term": fro_value,
        "ones_term": ones_value,
        "total_energy": total_value,
        "ones_to_fro_ratio": ratio,
        "ones_fraction_of_total": fraction,
    }


def empirical_energy_terms(
    weight: Tensor,
    outer_inputs: Tensor,
    outer_outputs: Tensor | None = None,
    eps: float = 1e-30,
) -> dict[str, float | int]:
    """Add the empirical anisotropic correction for an outer weight matrix.

    For rows ``a_n`` of ``outer_inputs``, this uses

        G = mean_n(a_n a_n^T),
        E_total = Tr(W^T W G) = mean_n ||W a_n||^2,
        E_aniso = E_total - Tr(W^T W G0).

    ``outer_outputs`` may contain the already-computed ``W a_n`` values. This
    avoids a second O(width^2) matrix multiplication during monitoring.
    """
    if weight.ndim != 2:
        raise ValueError("weight must be a 2-D matrix")
    if outer_inputs.ndim < 2 or outer_inputs.shape[-1] != weight.shape[1]:
        raise ValueError(
            "outer_inputs must have final dimension equal to weight input dimension"
        )

    inputs = outer_inputs.detach().reshape(-1, weight.shape[1])
    if inputs.shape[0] == 0:
        raise ValueError("outer_inputs must contain at least one sample")
    if outer_outputs is None:
        outputs = inputs.to(dtype=torch.float64) @ weight.detach().to(
            dtype=torch.float64
        ).T
    else:
        if (
            outer_outputs.ndim < 2
            or outer_outputs.shape[-1] != weight.shape[0]
            or outer_outputs.numel() // weight.shape[0] != inputs.shape[0]
        ):
            raise ValueError(
                "outer_outputs must match outer_inputs samples and weight output dimension"
            )
        outputs = outer_outputs.detach().reshape(-1, weight.shape[0]).to(
            dtype=torch.float64
        )

    isotropic = weight_energy_terms(weight, eps=eps)
    empirical_total = outputs.square().sum(dim=1).mean().item()
    isotropic_energy = float(isotropic["total_energy"])
    anisotropic_term = empirical_total - isotropic_energy
    ones_term = float(isotropic["ones_term"])
    return {
        **isotropic,
        "isotropic_energy": isotropic_energy,
        "anisotropic_term": anisotropic_term,
        "empirical_total_energy": empirical_total,
        # In the three-term decomposition, total_energy means the full
        # empirical energy, not merely the two-term G0 contribution.
        "total_energy": empirical_total,
        "anisotropic_to_isotropic_ratio": (
            anisotropic_term / isotropic_energy
            if abs(isotropic_energy) > eps
            else 0.0
        ),
        "anisotropic_fraction_of_total": (
            anisotropic_term / empirical_total
            if abs(empirical_total) > eps
            else 0.0
        ),
        "ones_fraction_of_isotropic": isotropic["ones_fraction_of_total"],
        "ones_fraction_of_total": (
            ones_term / empirical_total if abs(empirical_total) > eps else 0.0
        ),
        "probe_sample_count": inputs.shape[0],
    }


def _aggregate_weight_energy(
    layer_values: list[dict[str, float | int]],
) -> dict[str, float | int]:
    keys_to_sum = (
        "frobenius_norm_squared",
        "w_ones_norm_squared",
        "frobenius_term",
        "ones_term",
        "isotropic_energy",
        "anisotropic_term",
        "empirical_total_energy",
        "total_energy",
    )
    aggregate = {
        key: sum(layer[key] for layer in layer_values) for key in keys_to_sum
    }
    fro_value = aggregate["frobenius_term"]
    isotropic_value = aggregate["isotropic_energy"]
    total_value = aggregate["total_energy"]
    aggregate["ones_to_fro_ratio"] = (
        aggregate["ones_term"] / fro_value if fro_value > 1e-30 else 0.0
    )
    aggregate["ones_fraction_of_total"] = (
        aggregate["ones_term"] / total_value if total_value > 1e-30 else 0.0
    )
    aggregate["ones_fraction_of_isotropic"] = (
        aggregate["ones_term"] / isotropic_value
        if isotropic_value > 1e-30
        else 0.0
    )
    aggregate["anisotropic_to_isotropic_ratio"] = (
        aggregate["anisotropic_term"] / isotropic_value
        if abs(isotropic_value) > 1e-30
        else 0.0
    )
    aggregate["anisotropic_fraction_of_total"] = (
        aggregate["anisotropic_term"] / total_value
        if abs(total_value) > 1e-30
        else 0.0
    )
    aggregate["probe_sample_count"] = int(layer_values[0]["probe_sample_count"])
    aggregate["layer_count"] = len(layer_values)
    return aggregate


@torch.inference_mode()
def model_outer_weight_energy_diagnostics(
    model: GeodesicMLP,
    probe_images: Tensor,
    device: torch.device | None = None,
) -> dict:
    """Evaluate all three energy terms for each outer W1 on probe data."""
    block_values: dict[str, dict] = {}
    values_to_aggregate: list[dict[str, float | int]] = []
    if device is None:
        device = next(model.parameters()).device
    if probe_images.shape[0] == 0:
        raise ValueError("probe_images must contain at least one image")

    was_training = model.training
    model.eval()
    try:
        x = probe_images.to(device, non_blocking=True).flatten(start_dim=1)
        x = F.relu(model.input_projection(x))
        for block_index, block in enumerate(model.blocks):
            branch_layers = list(block.branch.layers.children())
            outer_linear = branch_layers[-1]
            if not isinstance(outer_linear, nn.Linear):
                raise TypeError("The final residual-branch layer must be nn.Linear")

            outer_inputs = x
            for layer in branch_layers[:-1]:
                outer_inputs = layer(outer_inputs)
            displacement = outer_linear(outer_inputs)
            terms = empirical_energy_terms(
                outer_linear.weight,
                outer_inputs,
                outer_outputs=displacement,
            )
            block_values[f"block_{block_index}.outer_W1"] = {
                "module": f"blocks.{block_index}.branch.layers.3.weight",
                **terms,
            }
            values_to_aggregate.append(terms)
            x = x + displacement if block.residual else displacement
    finally:
        model.train(was_training)

    return {
        "formula": (
            "((pi-1)/(2*pi))*||W1||_F^2 + "
            "(1/(2*pi))*||W1*1||_2^2 + Tr(W1^T*W1*H)"
        ),
        "empirical_G": "mean_n a_n*a_n^T, where a_n=ReLU(W2*ReLU(x_n))",
        "H": "empirical_G - ((pi-1)/(2*pi))*I - (1/(2*pi))*1*1^T",
        "selected_weight": "outer W1 in W1*ReLU(W2*x); second Linear in each block",
        "excluded_weights": "inner W2, input projection, and classifier",
        "ones_vector": "unnormalized; length equals W1 input dimension",
        "aggregate": _aggregate_weight_energy(values_to_aggregate),
        "blocks": block_values,
    }


def line_shape_scores(trajectory: Tensor, eps: float = 1e-12) -> tuple[Tensor, Tensor]:
    """Compute per-sample LSS (Eq. 30) and LSR (Eq. 28).

    trajectory has shape [batch, block_count + 1, width].
    """
    if trajectory.ndim != 3 or trajectory.shape[1] < 2:
        raise ValueError("trajectory must have shape [batch, >=2, width]")

    displacements = trajectory[:, 1:] - trajectory[:, :-1]
    segment_lengths = torch.linalg.vector_norm(displacements, dim=-1)
    unit_displacements = displacements / segment_lengths.clamp_min(eps).unsqueeze(-1)
    normalized_endpoint_distance = torch.linalg.vector_norm(
        unit_displacements.sum(dim=1), dim=-1
    )
    block_count = displacements.shape[1]
    lss = block_count / normalized_endpoint_distance.clamp_min(eps)

    path_length = segment_lengths.sum(dim=1)
    endpoint_distance = torch.linalg.vector_norm(
        trajectory[:, -1] - trajectory[:, 0], dim=-1
    )
    lsr = path_length / endpoint_distance.clamp_min(eps)
    return lss, lsr


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    count = 0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss_sum += criterion(logits, labels).item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        count += labels.numel()
    return loss_sum / count, correct / count


@torch.inference_mode()
def score_trajectory(model: GeodesicMLP, images: Tensor, device: torch.device) -> tuple[float, float]:
    model.eval()
    _, trajectory = model(images.to(device), return_trajectory=True)
    lss, lsr = line_shape_scores(trajectory)
    return lss.mean().item(), lsr.mean().item()


def optimal_assignment_score(source: Tensor, target: Tensor) -> float:
    """Compute OTS from Eq. (33) using a Jonker-Volgenant assignment solver."""
    if source.ndim != 2 or target.ndim != 2 or source.shape != target.shape:
        raise ValueError("source and target must be equally shaped [samples, features]")
    squared_cost = torch.cdist(source.float(), target.float()).square().cpu().numpy()
    rows, columns = linear_sum_assignment(squared_cost)
    return float(np.mean(rows == columns))


@torch.inference_mode()
def model_optimal_transport_score(
    model: GeodesicMLP, images: Tensor, device: torch.device
) -> float:
    """Compare x^(0) -> x^(n) with the optimal empirical assignment."""
    model.eval()
    _, trajectory = model(images.to(device), return_trajectory=True)
    source = trajectory[:, 0].cpu()
    target = trajectory[:, -1].cpu()
    return optimal_assignment_score(source, target)


@torch.inference_mode()
def projected_trajectory(
    model: GeodesicMLP,
    images: Tensor,
    projection: Tensor,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    _, trajectory = model(images.to(device), return_trajectory=True)
    return (trajectory.cpu() @ projection).numpy()
