"""Tests for the auction algorithm"""

import itertools

import numpy as np
import pytest

from matching import auction_algorithm, hungarian_algorithm
from matching.common import build_cost, get_random_similarity_matrix, is_valid


def brute_force_total(similarity, threshold):
    """
    Best possible total similarity, found by trying every assignment.
    Works only for tiny matrices (k! / (k-n)! variants).
    """
    cost = build_cost(similarity, threshold)
    n, k = cost.shape
    best_cost = min(
        sum(cost[i, cols[i]] for i in range(n))
        for cols in itertools.permutations(range(k), n)
    )
    # cost = 100 - similarity for real pairs and 100 for 'no donor',
    # so total similarity = 100 * n - total cost
    return 100 * n - best_cost


# ---------- brute force

@pytest.mark.parametrize("seed", range(20))
def test_matches_brute_force(seed):
    similarity = get_random_similarity_matrix(3, 4, seed=seed)
    result = auction_algorithm.solve(similarity, 50)
    assert result["total"] == pytest.approx(brute_force_total(similarity, 50))


# ---------- hungarian

@pytest.mark.parametrize("n, m", [(5, 5), (10, 15), (50, 80), (200, 300)])
@pytest.mark.parametrize("threshold", [0, 50, 60, 80])
def test_matches_hungarian(n, m, threshold):
    similarity = get_random_similarity_matrix(n, m, seed=n + m)
    auction = auction_algorithm.solve(similarity, threshold)
    hungarian = hungarian_algorithm.solve(similarity, threshold)
    assert auction["total"] == pytest.approx(hungarian["total"])


# ---------- valid assignment

@pytest.mark.parametrize("seed", range(10))
def test_result_is_valid(seed):
    similarity = get_random_similarity_matrix(30, 45, seed=seed)
    result = auction_algorithm.solve(similarity, 60)
    assert is_valid(result, similarity, 60)


# ---------- edge cases

def test_one_recipient_one_donor():
    result = auction_algorithm.solve(np.array([[90.0]]), 60)
    assert result["pairs"] == [0]


def test_one_recipient_below_threshold():
    result = auction_algorithm.solve(np.array([[30.0]]), 60)
    assert result["pairs"] == [None]
    assert result["unmatched"] == [0]


def test_all_below_threshold():
    similarity = np.full((3, 4), 10.0)
    result = auction_algorithm.solve(similarity, 60)
    assert result["n_matched"] == 0
    assert result["total"] == 0


def test_equal_scores():
    similarity = np.full((4, 6), 80.0)
    result = auction_algorithm.solve(similarity, 60)
    assert result["n_matched"] == 4
    assert is_valid(result, similarity, 60)


def test_fractional_scores():
    similarity = get_random_similarity_matrix(50, 70) + 0.25
    auction = auction_algorithm.solve(similarity, 60)
    hungarian = hungarian_algorithm.solve(similarity, 60)
    assert auction["total"] == pytest.approx(hungarian["total"])


def test_bad_eps_raises():
    with pytest.raises(ValueError):
        auction_algorithm.solve(np.array([[90.0]]), 60, eps=0)