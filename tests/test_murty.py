"""Tests for Murty's algorithm and backup donors."""

import sys
from itertools import permutations
import numpy as np
from tests.checks import check, check_true, summary

from matching.murty_algorithm import k_best, backups
from matching.hungarian_algorithm import solve
from matching.common import get_random_similarity_matrix, build_cost, is_valid


def known_example():
    """Checks a fixed 3x3 matrix (five best totals are known in advance)."""
    similarity = np.array([[90, 85, 10], [88, 20, 15], [30, 70, 60]])
    return [
        check(
            "3x3, k=5, threshold=60",
            [assign["total"] for assign in k_best(similarity, k=5, threshold=60)],
            [233, 173, 160, 158, 150],
        )
    ]


def brute_force():
    """Compares the first k totals with every assignment sorted by total (small matrices 3x5)."""
    results = []
    n, m = 3, 5
    for seed in range(20):
        similarity = get_random_similarity_matrix(n, m, seed)
        cost = build_cost(similarity, 60)

        totals = []
        for assignment in permutations(range(m + n), n):
            total_cost = sum(cost[r][d] for r, d in enumerate(assignment))
            if not np.isinf(total_cost):
                totals.append(100 * n - total_cost)

        k = seed % 5 + 2
        results.append(
            check(
                f"3x5 random matrix, threshold=60, {seed=}, {k=}, brute-forced",
                [a["total"] for a in k_best(similarity, k, 60)],
                [int(t) for t in sorted(totals, reverse=True)[:k]],
            )
        )
    return results


def properties():
    """
    Checks that the k assignments are sorted, distinct and valid,
    and that k = 1 equals solve().
    """
    results = []
    n, m, k = 10, 15, 6

    for seed in range(5):
        similarity = get_random_similarity_matrix(n, m, seed)
        assignments = k_best(similarity, k, 60)
        totals = [a["total"] for a in assignments]

        results.append(
            check(f"{seed=}, totals are sorted", totals, sorted(totals, reverse=True))
        )
        results.append(
            check(
                f"{seed=}, assignments are distinct",
                len({tuple(a["pairs"]) for a in assignments}),
                len(assignments),
            )
        )
        results.append(
            check_true(
                f"{seed=}, every assignment is valid",
                all(is_valid(a, similarity, 60) for a in assignments),
            )
        )
        results.append(
            check(
                f"{seed=}, k=1 equals solve()",
                k_best(similarity, 1, 60)[0]["pairs"],
                solve(similarity, 60)["pairs"],
            )
        )

    return results


def edge_cases():
    """Checks k larger than the number of assignments, all pairs below the threshold, n = 1."""
    results = []

    # 1. k larger than the number of possible assignments
    results.append(
        check(
            "k=10 on 1x1", [a["pairs"] for a in k_best([[90]], 10, 60)], [[0], [None]]
        )
    )

    # 2. all pairs below the threshold
    below = k_best(np.full(shape=(2, 3), fill_value=10), 5, 60)
    results.append(check("2x3 all below threshold, one assignment", len(below), 1))
    results.append(check("2x3 all below threshold, total", below[0]["total"], 0))

    # 3. n = 1
    results.append(
        check(
            "n=1, m=3",
            [a["pairs"] for a in k_best([[15, 95, 67]], 3, 60)],
            [[1], [2], [None]],
        )
    )

    return results


def backup_cases():
    """Checks that backups hold no main donor, no None and no repeats, at most n_backups each."""
    results = []
    similarity = np.array([[90, 85, 10], [88, 20, 15], [30, 70, 60]], dtype=float)

    results.append(
        check(
            "3x3 known backups",
            backups(similarity, 5, 60, 3),
            [[(0, 90)], [], [(1, 70)]],
        )
    )
    results.append(
        check("n_backups=0 gives nothing", backups(similarity, 5, 60, 0), [[], [], []])
    )
    results.append(
        check(
            "all below threshold gives nothing",
            backups(np.full(shape=(2, 3), fill_value=10), 5, 60),
            [[], []],
        )
    )

    n, m, k, n_backups = 10, 15, 8, 3
    for seed in range(5):
        similarity = get_random_similarity_matrix(n, m, seed)
        main_donors = solve(similarity, 60)["pairs"]
        all_backups = backups(similarity, k, 60, n_backups)

        results.append(
            check_true(
                f"{seed=}, donors are real, not the main one and not repeated",
                all(
                    len({d for d, _ in row}) == len(row)
                    and all(d is not None and d != main for d, _ in row)
                    for main, row in zip(main_donors, all_backups)
                ),
            )
        )
        results.append(
            check_true(
                f"{seed=}, at most {n_backups} backups, scores match the matrix",
                all(
                    len(row) <= n_backups
                    and all(score == similarity[r][d] >= 60 for d, score in row)
                    for r, row in enumerate(all_backups)
                ),
            )
        )

    return results


def main():
    """Runs every group of checks and prints the summary."""
    results = (
        known_example() + brute_force() + properties() + edge_cases() + backup_cases()
    )
    sys.exit(summary(results))


if __name__ == "__main__":
    main()
