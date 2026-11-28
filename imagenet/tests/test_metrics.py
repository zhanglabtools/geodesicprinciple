from itertools import permutations

import numpy as np
import pytest
import torch

from metric import line_scores, summarize, transport_score


def trajectory(points):
    return [torch.tensor([p], dtype=torch.float64) for p in points]


def test_unequal_length_straight_track():
    scores = line_scores(trajectory([[0, 0], [1, 2], [10, 20], [100, 200]]))
    assert scores["lss"][0] == pytest.approx(1)
    assert scores["lsr"][0] == pytest.approx(1)


def test_lss_is_not_lsr():
    scores = line_scores(trajectory([[0, 0], [1, 0], [1, 10]]))
    assert scores["lss"][0] == pytest.approx(np.sqrt(2))
    assert scores["lsr"][0] == pytest.approx(11 / np.sqrt(101))


def test_five_segment_backtracking():
    assert line_scores(trajectory([[0], [2], [1], [3], [2], [4]]))["lss"][0] == pytest.approx(5)


def test_degenerate_cases_are_explicit():
    stationary = line_scores(trajectory([[0], [0], [0]]))
    assert np.isnan(stationary["lss"][0]) and np.isnan(stationary["lsr"][0])
    assert stationary["zero_step"][0]
    reverse = line_scores(trajectory([[0], [1], [0]]))
    assert np.isinf(reverse["lss"][0]) and np.isinf(reverse["lsr"][0])
    stats = summarize([1, 2, np.nan, np.inf])
    assert np.isinf(stats["mean"])
    assert stats["finite_mean"] == 1.5 and stats["nan_count"] == 1


def test_invalid_trajectory_rejected():
    with pytest.raises(ValueError):
        line_scores([torch.ones(2, 3), torch.ones(2, 4)])
    with pytest.raises(ValueError):
        line_scores(trajectory([[0], [np.nan]]))


def test_ots_identity_and_permutation():
    x = np.array([[0., 0.], [10., 2.], [3., 20.]])
    assert transport_score(x, x)["ots"] == 1
    result = transport_score(x, x[[1, 2, 0]])
    assert result["ots"] == 0
    np.testing.assert_array_equal(result["permutation"], [2, 0, 1])
    assert result["optimal_cost_mean"] == 0


@pytest.mark.parametrize("row_chunk,feature_chunk", [(1, 1), (2, 3), (99, 99)])
def test_exact_assignment_against_brute_force(row_chunk, feature_chunk):
    rng = np.random.default_rng(7)
    x, y = rng.normal(size=(5, 7)), rng.normal(size=(5, 7)) + 3
    result = transport_score(x, y, row_chunk, feature_chunk)
    brute = min(np.square(x - y[list(p)]).sum(axis=1).mean() for p in permutations(range(5)))
    assert result["optimal_cost_mean"] == pytest.approx(brute, abs=1e-12)
    reordered = [2, 0, 4, 1, 3]
    assert transport_score(x[reordered], y[reordered])["ots"] == result["ots"]


def test_shift_and_ties():
    x = np.array([[0.], [1.], [4.]])
    assert transport_score(x + 1e8, x + 1e8 + 20)["ots"] == 1
    tied = transport_score(np.zeros((3, 2)), np.ones((3, 2)))
    assert tied["identity_is_optimal_within_tolerance"]
    assert 0 <= tied["ots"] <= 1


def test_invalid_endpoints_rejected():
    with pytest.raises(ValueError):
        transport_score(np.zeros((1, 2)), np.zeros((1, 2)))
    with pytest.raises(ValueError):
        transport_score(np.zeros((2, 2)), np.full((2, 2), np.nan))
