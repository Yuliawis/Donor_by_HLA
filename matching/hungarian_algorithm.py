"""Hungarian algorithm (temp version)"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from matching.common import build_cost, decode, get_random_similarity_matrix


def hungarian(cost):
    """
    A temp hungarian algorithm itself.
    Uses scipy version for now.

    Finds the cheapest assignment (each row gets one column).

    Returns (col_of_row, total_cost, u, v); u and v are potentials and are None for now.
    """
    rows, col_of_row = linear_sum_assignment(cost)

    #       col_of_row,     total cost,                         u, v
    return col_of_row, np.sum(cost[rows, col_of_row]), None, None


# ===> USE THIS <===
def solve(similarity, threshold):
    """
    Best assignment of donors to recipients.

    similarity: n x m similarity matrix (0-100), rows = recipients, columns = donors.
    threshold: minimum similarity to make a pair (e.g. 60%).

    Returns a dict:
    - pairs: donor index for each recipient, or None (no donor);
    - scores: similarity of each pair, or None;
    - total: sum of similarities;
    - n_matched: number of recipients with a donor;
    - unmatched: indices of recipients without a donor.
    """
    col_of_row, _, _, _ = hungarian(build_cost(similarity, threshold))
    return decode(col_of_row, similarity)


def main():
    """A showcase."""
    similarity = np.array([[90, 85, 10], [88, 20, 15], [30, 70, 60]])
    print(solve(similarity, threshold=80))

    similarity = get_random_similarity_matrix(5, 8)  # u can specify a seed for testing
    print(similarity)  # generated matrix looks like this <--

    similarity = get_random_similarity_matrix(200, 300)
    res = solve(similarity, threshold=60)
    print(
        f'\nrandom 200x300, threshold 60: total {res["total"]:.0f}, '
        f'matched {res["n_matched"]}, without donor {len(res["unmatched"])}'
    )


if __name__ == "__main__":
    main()
