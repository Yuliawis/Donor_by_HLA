"""Code that implements greedy algorithm"""

import numpy as np

from matching.common import build_cost, decode


def greedy(cost):
    """
    Greedy algorithm: repeatedly takes the cheapest pair whose
    recipient and donor (column) are both still free.

    Forbidden pairs (inf) can never be chosen, so they are dropped first.
    The allowed pairs are sorted by cost at once with np.argsort (fast, in C),
    then we walk through them from the cheapest one.

    Returns col_of_row: column index of cost matrix for each row.
    """
    cost = np.asarray(cost, dtype=float)
    n, k = cost.shape

    # only allowed pairs (finite cost), in row-major order
    rows, cols = np.nonzero(np.isfinite(cost))
    # sort them by cost; "stable" keeps row-major order on ties
    order = np.argsort(cost[rows, cols], kind="stable")
    rows, cols = rows[order].tolist(), cols[order].tolist()

    row_used = [False] * n
    col_used = [False] * k
    col_of_row = [None] * n
    matched = 0

    for recipient, donor in zip(rows, cols):
        if row_used[recipient] or col_used[donor]:
            continue

        col_of_row[recipient] = donor
        row_used[recipient] = True
        col_used[donor] = True

        matched += 1
        if matched == n:
            break

    return col_of_row


def solve(similarity, threshold):
    """
    Greedy assignment of donors to recipients.
    Same interface and result format as hungarian solve().
    """
    return decode(greedy(build_cost(similarity, threshold)), similarity)
