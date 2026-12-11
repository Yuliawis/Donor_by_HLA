"""Hungarian algorithm with potentials (Dijkstra-based)."""

import numpy as np
from matching.common import build_cost, decode


def hungarian(cost):
    """
    Hungarian algorithm (with potentials u, v).

    Finds the cheapest assignment; each row gets its own column, total cost is minimal.

    cost: n x m cost matrix, n <= m; inf means the pair is forbidden.

    Returns (col_of_row, total_cost, u, v):
    - col_of_row: column index for each row;
    - total_cost: sum of the chosen costs;
    - u, v: potentials (may be useful for checking the answer in tests).
    """
    cost = np.asarray(cost, dtype=float)

    r_n = cost.shape[0]
    d_n = cost.shape[1]

    u, v = np.zeros(shape=r_n, dtype=float), np.zeros(shape=d_n, dtype=float)

    col_of_row = np.full(shape=r_n, fill_value=-1)  # donors for recipients
    row_of_col = np.full(shape=d_n, fill_value=-1)  # recipients for donors

    def phase(r):
        """Adds row r: finds the cheapest chain with Dijkstra, updates u, v and the pairs."""
        # boolean mask for settled donors
        settled = np.full(shape=d_n, fill_value=False)

        dist = cost[r] - u[r] - v
        prev = np.full(shape=d_n, fill_value=r)

        d = np.argmin(dist)
        if np.isinf(dist[d]):
            raise ValueError("No valid assignment exists")

        settled[d] = True

        r_old = row_of_col[d]
        while r_old != -1:
            for d_next in np.argwhere(~settled).ravel():
                d_next_dist = cost[r_old, d_next] - u[r_old] - v[d_next]
                if dist[d] + d_next_dist < dist[d_next]:
                    dist[d_next] = dist[d] + d_next_dist
                    prev[d_next] = r_old

            masked = np.where(settled, np.inf, dist)
            d = np.argmin(masked)
            if np.isinf(masked[d]):
                raise ValueError("No valid assignment exists")

            settled[d] = True
            r_old = row_of_col[d]

        # cost of the cheapest chain = distance Dijkstra reached when an unassigned column is found
        max_dist = dist[d]
        settled[d] = False  # exclude the finish (shift is 0, has no owner)

        # update potentials
        u[r] += max_dist
        v[settled] -= max_dist - dist[settled]
        u[row_of_col[settled]] += max_dist - dist[settled]

        # flip the chain (reassign pairs going back along prev)
        d_curr = d
        while d_curr != -1:
            r_curr = prev[d_curr]

            row_of_col[d_curr] = r_curr
            col_of_row[r_curr], d_curr = d_curr, col_of_row[r_curr]

    for r in range(r_n):
        phase(r)

    return col_of_row, np.sum(cost[np.arange(r_n), col_of_row]), u, v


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
