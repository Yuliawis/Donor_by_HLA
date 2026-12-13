"""The animation trace must give exactly the same answer as hungarian()."""

import sys

import numpy as np
from tests.checks import check, summary

from matching.common import build_cost, get_random_similarity_matrix
from matching.hungarian_algorithm import hungarian
from matching.hungarian_trace import trace


def same_as_hungarian():
    """Traced col_of_row and final u, v equal those of hungarian() on random matrices."""
    results = []
    for seed in range(30):
        n, m = 2 + seed % 5, 3 + seed % 6
        similarity = get_random_similarity_matrix(n, m, seed)
        threshold = (40, 50, 60)[seed % 3]
        col_of_row, _, u, v = hungarian(build_cost(similarity, threshold))
        steps, traced = trace(similarity, threshold)
        last = steps[-1]["state"]
        results.append(
            check(
                f"{n}x{m} seed={seed}, threshold={threshold}",
                (list(traced), np.allclose(last["u"], u), np.allclose(last["v"], v)),
                (list(col_of_row), True, True),
            )
        )
    return results


if __name__ == "__main__":
    sys.exit(summary(same_as_hungarian()))
