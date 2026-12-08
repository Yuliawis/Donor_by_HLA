"""Shared helpers for all matching algorithms."""

import numpy as np

MAX_SCORE = 100


def build_cost(similarity, threshold):
    """
    Turns a similarity matrix into a cost matrix.

    similarity: n x m similarity matrix (0-100), rows = recipients, columns = donors.
    threshold: minimum similarity to make a pair (e.g. 60%).

    Returns a matrix (n x (m + n)):
    - first m columns: 100 - similarity (inf if below threshold);
    - last n columns: 'no donor' option, one per recipient (cost 100).
    """
    similarity = np.asarray(similarity, dtype=float)
    n, m = similarity.shape
    cost = np.full(shape=(n, n + m), fill_value=np.inf)
    allowed = similarity >= threshold
    cost[:, :m][allowed] = MAX_SCORE - similarity[allowed]
    cost[np.arange(n), m + np.arange(n)] = MAX_SCORE
    return cost


def decode(col_of_row, similarity):
    """
    Converts an assignment (column index of cost matrix for each row)
    into a readable result. None means 'no donor'.

    Returns a dict:
    - pairs: donor index for each recipient, or None (no donor);
    - scores: similarity of each pair, or None;
    - total: sum of similarities;
    - n_matched: number of recipients with a donor;
    - unmatched: indices of recipients without a donor.
    """
    similarity = np.asarray(similarity, dtype=float)
    n, m = similarity.shape

    pairs = [int(j) if j is not None and j < m else None for j in col_of_row]
    scores = [
        float(similarity[i, d]) if d is not None else None for i, d in enumerate(pairs)
    ]
    unmatched = [i for i, d in enumerate(pairs) if d is None]

    return {
        "pairs": pairs,
        "scores": scores,
        "total": float(sum(s for s in scores if s is not None)),
        "n_matched": n - len(unmatched),
        "unmatched": unmatched,
    }


def is_valid(result, similarity, threshold):
    """
    Checks that a result is a correct assignment (useful in tests):
    each donor is used at most once and every pair is above the threshold.
    """
    similarity = np.asarray(similarity, dtype=float)
    donors = [d for d in result["pairs"] if d is not None]
    if len(donors) != len(set(donors)):
        return False
    return all(
        similarity[i, d] >= threshold
        for i, d in enumerate(result["pairs"])
        if d is not None
    )


def get_random_similarity_matrix(n, m, seed=67):
    """Random n x m similarity matrix for testing (NOT real HLA data)."""
    rng = np.random.default_rng(seed)
    points = rng.binomial(n=20, p=0.5, size=(n, m))  # 0..20 points, mostly ~10
    return points * 5.0
