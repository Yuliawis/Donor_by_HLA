"""Hungarian algorithm (temp version)"""

import numpy as np
from scipy.optimize import linear_sum_assignment

MAX_SCORE = 100


def build_cost(similarity, threshold):
    """
    Turns raw similarity matrix into a cost matrix for the hungarian algorithm.

    similarity: n x m similarity matrix (0-100), rows = recipients, columns = donors.
    threshold: minimum similarity to make a pair (e.g. 60%).

    Returns a matrix (n x (m + n)):
    - first m columns: 100 - similarity (inf if below threshold);
    - last n columns: 'no donor' option, one per recipient (cost 100).
    """
    similarity = np.asarray(similarity, dtype=float)
    n, m = similarity.shape
    cost = np.full(shape=(n, n + m), fill_value=np.inf)
    cost[:, :m][similarity >= threshold] = (
        MAX_SCORE - similarity[similarity >= threshold]
    )
    for i in range(n):
        cost[i, m + i] = MAX_SCORE
    return cost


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


def decode(col_of_row, similarity):
    """
    Converts the hungarian result into a readable assignment.
    None means 'no donor'.
    """
    similarity = np.asarray(similarity, dtype=float)
    n, m = similarity.shape

    pairs = [int(j) if j < m else None for j in col_of_row]
    scores = [
        float(similarity[i, d]) if d is not None else None for i, d in enumerate(pairs)
    ]
    unmatched = [i for i, d in enumerate(pairs) if d is None]

    return {
        "pairs": pairs,
        "scores": scores,
        "total": float(sum(score for score in scores if score is not None)),
        "n_matched": n - len(unmatched),
        "unmatched": unmatched,
    }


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


# ---------------------------------------------------------------------------
# ===> TEMPORARY DATA GENERATOR (u can use it for now) <===
# ---------------------------------------------------------------------------
def get_random_similarity_matrix(n, m, seed=67):
    """Random n x m similarity matrix for testing (NOT real HLA data)."""
    rng = np.random.default_rng(seed)
    points = rng.binomial(n=20, p=0.5, size=(n, m))  # 0..20 points, mostly ~10
    return points * 5.0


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
