"""Tests for hungarian algorithm."""

import sys
from itertools import permutations
import numpy as np
from scipy.optimize import linear_sum_assignment
from tests.checks import check, check_close, check_true, check_raises, summary

from matching.hungarian_algorithm import solve, hungarian
from matching.common import get_random_similarity_matrix, build_cost, decode


def known_example():
    """Checks a fixed 3x3 matrix with a known answer."""
    similarity = np.array([[90, 85, 10], [88, 20, 15], [30, 70, 60]])
    return [
        check("3x3, threshold=60", solve(similarity, 60)["total"], 233),
        check("3x3, threshold=80", solve(similarity, 80)["total"], 173),
    ]


def brute_force():
    """Compares solve() with trying every assignment, on small 3x5 matrices."""
    results = []
    n, m = 3, 5
    for seed in range(20):
        similarity = get_random_similarity_matrix(n, m, seed)
        cost = build_cost(similarity, 60)

        best_cost = float("inf")
        for assignment in permutations(range(m + n), n):
            best_cost = min(
                best_cost,
                sum(cost[r][d] for r, d in enumerate(assignment)),
            )

        results.append(
            check_close(
                "3x5 random matrix, threshold=60, brute-forced",
                solve(similarity, 60)["total"],
                100 * n - best_cost,
            )
        )
    return results


def edge_cases():
    """Checks n = 1, n = m, all pairs below the threshold, equal scores, n > m."""
    results = []

    # 1. n = 1
    results.append(check("n=1, m=3", solve([[15, 95, 67]], 60)["pairs"], [1]))
    results.append(check("n=1, m=1", solve([[67]], 60)["total"], 67))
    results.append(
        check("n=1, m=1 and below threshold", solve([[15]], 60)["n_matched"], 0)
    )

    # 2. n = m
    results.append(
        check("n=m", solve([[60, 65, 90], [2, 17, 90], [60, 70, 70]], 60)["total"], 220)
    )

    # 3. all below threshold
    results.append(
        check(
            "5x5, all below threshold",
            solve([[50] * 5 for _ in range(5)], 60)["n_matched"],
            0,
        )
    )

    # 4. equal score
    results.append(
        check(
            "4x6, equal scores",
            solve([[80] * 6 for _ in range(4)], 60)["n_matched"],
            4,
        )
    )

    # 5. n > m
    results.append(
        check(
            "n>m",
            solve([[90] for _ in range(3)], 60)["pairs"],
            [None, None, 0],
        )
    )

    return results


def error_cases():
    """Checks that hungarian() raises ValueError when no assignment exists."""
    results = []

    results.append(
        check_raises("no allowed column", ValueError, hungarian, [[np.inf, np.inf]])
    )
    results.append(
        check_raises("n>m_allowed", ValueError, hungarian, [[1, np.inf], [2, np.inf]])
    )

    return results


def scipy_comparison():
    """Compares solve() with scipy.optimize.linear_sum_assignment on random matrices."""
    results = []
    for n, m in [(5, 5), (10, 15), (50, 80), (200, 300)]:
        for threshold in [0, 50, 60, 80]:
            similarity = get_random_similarity_matrix(n, m, seed=n + m)
            fractional_scores = False
            if n % 10 or threshold % 20:
                similarity += 0.25
                fractional_scores = True
            cost = build_cost(similarity, threshold)
            _, col_of_row = linear_sum_assignment(cost)
            scipy_total = decode(col_of_row, similarity)["total"]
            results.append(
                check_close(
                    f"{n=}, {m=}, {threshold=}, scipy comparison"
                    + (", fractional scores" if fractional_scores else ""),
                    solve(similarity, threshold)["total"],
                    scipy_total,
                )
            )
    return results


def potentials():
    """Checks the optimality certificate (potentials returned by hungarian)."""
    results = []
    for n, m in [(5, 5), (10, 15), (50, 80)]:
        for threshold in [0, 60]:
            similarity = get_random_similarity_matrix(n, m, seed=n + m)
            cost = build_cost(similarity, threshold)
            col_of_row, total_cost, u, v = hungarian(cost)
            reduced = cost - u[:, None] - v

            results.append(
                check_close(
                    f"{n=}, {threshold=}, sum(u) + sum(v) = total cost",
                    u.sum() + v.sum(),
                    total_cost,
                )
            )
            results.append(
                check_true(
                    f"{n=}, {threshold=}, chosen pairs have a reduced cost of 0",
                    np.allclose(reduced[np.arange(n), col_of_row], 0),
                )
            )
            results.append(
                check_true(
                    f"{n=}, {threshold=}, every reduced cost is non-negative",
                    bool(np.all(reduced >= -1e-9)),
                )
            )
    return results


def main():
    """Runs every group of checks and prints the summary."""
    results = (
        known_example()
        + brute_force()
        + edge_cases()
        + error_cases()
        + scipy_comparison()
        + potentials()
    )
    sys.exit(summary(results))


if __name__ == "__main__":
    main()
