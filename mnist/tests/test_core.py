import math

import torch

from model import GeodesicMLP
from metric import (
    empirical_energy_terms,
    line_shape_scores,
    model_outer_weight_energy_diagnostics,
    optimal_assignment_score,
    weight_energy_terms,
)


def test_straight_trajectory_has_unit_scores() -> None:
    start = torch.tensor([[0.0, 0.0], [1.0, -1.0]])
    end = torch.tensor([[5.0, 0.0], [1.0, 4.0]])
    times = torch.linspace(0.0, 1.0, steps=6).view(1, 6, 1)
    trajectory = start[:, None, :] * (1.0 - times) + end[:, None, :] * times

    lss, lsr = line_shape_scores(trajectory)

    torch.testing.assert_close(lss, torch.ones_like(lss))
    torch.testing.assert_close(lsr, torch.ones_like(lsr))


def test_bent_trajectory_has_score_above_one() -> None:
    trajectory = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]])

    lss, lsr = line_shape_scores(trajectory)

    assert lss.item() > 1.0
    assert lsr.item() > 1.0


def test_identical_pairing_has_perfect_ots() -> None:
    source = torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]])

    assert optimal_assignment_score(source, source.clone()) == 1.0


def test_model_returns_one_state_per_block_boundary() -> None:
    model = GeodesicMLP(width=16, blocks=3, architecture="resnet")
    images = torch.randn(4, 1, 28, 28)

    logits, trajectory = model(images, return_trajectory=True)

    assert logits.shape == (4, 10)
    assert trajectory.shape == (4, 4, 16)


def test_plain_network_initialization_preserves_activation_scale() -> None:
    model = GeodesicMLP(width=128, blocks=5, architecture="plain")
    images = torch.rand(256, 1, 28, 28)

    _, trajectory = model(images, return_trajectory=True)
    state_second_moments = trajectory.square().mean(dim=(0, 2))

    assert torch.all(state_second_moments > 1e-3)
    assert torch.all(state_second_moments < 10.0)


def test_resnet_initialization_keeps_residual_flow_stable() -> None:
    model = GeodesicMLP(width=128, blocks=5, architecture="resnet")
    images = torch.rand(256, 1, 28, 28)

    _, trajectory = model(images, return_trajectory=True)
    state_second_moments = trajectory.square().mean(dim=(0, 2))

    assert torch.all(state_second_moments > 1e-3)
    assert torch.all(state_second_moments < 10.0)
    assert state_second_moments[-1] < 4.0 * state_second_moments[0]


def test_weight_energy_terms_for_identity_matrix() -> None:
    terms = weight_energy_terms(torch.eye(2))

    assert math.isclose(terms["frobenius_norm_squared"], 2.0)
    assert math.isclose(terms["w_ones_norm_squared"], 2.0)
    assert math.isclose(terms["frobenius_term"], (math.pi - 1.0) / math.pi)
    assert math.isclose(terms["ones_term"], 1.0 / math.pi)
    assert math.isclose(terms["total_energy"], 1.0)
    assert math.isclose(terms["ones_to_fro_ratio"], 1.0 / (math.pi - 1.0))


def test_empirical_anisotropic_term_matches_explicit_trace() -> None:
    weight = torch.tensor([[1.0, -0.5], [0.25, 2.0]], dtype=torch.float64)
    outer_inputs = torch.tensor(
        [[1.0, 0.0], [0.5, 2.0], [3.0, -1.0]], dtype=torch.float64
    )

    terms = empirical_energy_terms(weight, outer_inputs)
    empirical_g = outer_inputs.T @ outer_inputs / outer_inputs.shape[0]
    g0 = (
        ((math.pi - 1.0) / (2.0 * math.pi)) * torch.eye(2, dtype=torch.float64)
        + (1.0 / (2.0 * math.pi)) * torch.ones(2, 2, dtype=torch.float64)
    )
    h = empirical_g - g0
    expected_anisotropic = torch.trace(weight.T @ weight @ h).item()

    assert math.isclose(
        terms["anisotropic_term"], expected_anisotropic, rel_tol=1e-12, abs_tol=1e-12
    )
    assert math.isclose(
        terms["total_energy"],
        terms["frobenius_term"]
        + terms["ones_term"]
        + terms["anisotropic_term"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_weight_energy_diagnostics_select_only_outer_w1_from_each_block() -> None:
    model = GeodesicMLP(width=8, blocks=3, architecture="resnet")
    probe_images = torch.rand(11, 1, 28, 28)

    diagnostics = model_outer_weight_energy_diagnostics(model, probe_images)

    assert diagnostics["aggregate"]["layer_count"] == 3
    assert set(diagnostics["blocks"]) == {
        "block_0.outer_W1",
        "block_1.outer_W1",
        "block_2.outer_W1",
    }
    assert all(
        value["module"].endswith("branch.layers.3.weight")
        for value in diagnostics["blocks"].values()
    )
    assert diagnostics["aggregate"]["probe_sample_count"] == 11
    for value in diagnostics["blocks"].values():
        assert math.isclose(
            value["total_energy"],
            value["frobenius_term"]
            + value["ones_term"]
            + value["anisotropic_term"],
            rel_tol=1e-6,
            abs_tol=1e-6,
        )
        assert value["total_energy"] >= 0.0
