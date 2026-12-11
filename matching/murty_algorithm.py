"""Murty algorithm: k best assignments and backup donors."""

import heapq
import numpy as np
from matching.hungarian_algorithm import hungarian
from matching.common import build_cost, decode


def get_inherited_cost(cost_parent, fixed, banned):
    """Applies parent's cost restrictions and returns new cost matrix."""
    cost_child = np.copy(cost_parent)
    for r, d in fixed:
        cost_child[r, :d] = np.inf
        cost_child[r, d + 1 :] = np.inf
        cost_child[:r, d] = np.inf
        cost_child[r + 1 :, d] = np.inf

    for r, d in banned:
        cost_child[r, d] = np.inf
    return cost_child


def fix_pairs(cost_murty, fixed, col_of_row, l):
    """
    Fixes (l - 1) pairs in cost matrix.
    Modifies matrix in-place.
    Returns the child's fixed pairs.
    """
    fixed_murty = fixed.copy()
    for i, j in enumerate(col_of_row[len(fixed_murty) : l], start=len(fixed_murty)):
        cost_murty[i, :j] = np.inf
        cost_murty[i, j + 1 :] = np.inf
        cost_murty[:i, j] = np.inf
        cost_murty[i + 1 :, j] = np.inf
        fixed_murty.append((i, j))
    return fixed_murty


def forbid_pair(cost_murty, banned, col_of_row, l):
    """
    Forbids l's pair in cost matrix.
    Modifies matrix in-place.
    Returns the child's banned pairs.
    """
    banned_murty = banned.copy() + [(l, col_of_row[l])]
    cost_murty[banned_murty[-1]] = np.inf
    return banned_murty


# ===> USE THIS <===
def k_best(similarity, k, threshold):
    """
    k best assignments of donors to recipients, in order from best to worst.

    similarity: n x m similarity matrix (0-100), rows = recipients, columns = donors.
    k: how many assignments to find.
    threshold: minimum similarity to make a pair (e.g. 60%).

    Returns a list of up to k dicts, each in the same format as solve().
    """
    cost = build_cost(similarity, threshold)
    k_best_assignments = []

    # best assignment
    best_col_of_row, best_total_cost, _, _ = hungarian(cost)

    # (total, counter, col_of_rows, fixed, banned)
    assignments = [
        (best_total_cost, 0, {"col_of_row": best_col_of_row, "fixed": [], "banned": []})
    ]

    counter = 1
    while assignments and len(k_best_assignments) < k:
        _, _, dict_ = heapq.heappop(assignments)
        col_of_row, fixed, banned = (
            dict_["col_of_row"],
            dict_["fixed"],
            dict_["banned"],
        )

        k_best_assignments.append(decode(col_of_row, similarity))

        cost_base = get_inherited_cost(cost, fixed, banned)
        for l in range(len(fixed), len(cost)):
            cost_murty = np.copy(cost_base)

            # fix l - 1 pairs
            fixed_murty = fix_pairs(cost_murty, fixed, col_of_row, l)

            # forbid l pair
            banned_murty = forbid_pair(cost_murty, banned, col_of_row, l)

            try:
                col_of_row_murty, total_cost_murty, _, _ = hungarian(cost_murty)
            except ValueError:
                continue

            heapq.heappush(
                assignments,
                (
                    total_cost_murty,
                    counter,
                    {
                        "col_of_row": col_of_row_murty,
                        "fixed": fixed_murty,
                        "banned": banned_murty,
                    },
                ),
            )
            counter += 1

    return k_best_assignments


# ===> USE THIS <===
def backups(similarity, k, threshold, n_backups=3):
    """
    Backup donors for each recipient.

    similarity: n x m similarity matrix (0-100), rows = recipients, columns = donors.
    k: how many Murty assignments to look through (e.g. 10).
    threshold: minimum similarity to make a pair (e.g. 60%).
    n_backups: max number of backups per recipient.

    Returns a list of length n: for each recipient a list of tuples (donor, similarity),
    without the main donor (can be empty).
    """
    similarity = np.asarray(similarity, dtype=float)

    k_best_assignment = k_best(similarity, k, threshold)
    main_donors = k_best_assignment[0]["pairs"]

    all_backups = [[] for _ in range(len(similarity))]
    for assignment in k_best_assignment:
        for r, (d, score) in enumerate(zip(assignment["pairs"], assignment["scores"])):
            all_backups[r].append((d, score))

    refined_backups = [[] for _ in range(len(similarity))]
    for r, donors in enumerate(all_backups):
        considered = set()
        for d, score in donors:
            if d is None or d == main_donors[r] or d in considered:
                continue
            refined_backups[r].append((d, score))
            considered.add(d)
        refined_backups[r] = refined_backups[r][:n_backups]

    return refined_backups
