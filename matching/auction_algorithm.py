"""Code that implements auction algorithm"""

import numpy as np
from matching.common import build_cost, decode

EPS = 1e-5


def auction_algorithm(benefit, allowed):
    """
    Bertsekas auction algorithm which finds an assignment with maximum total benefit.

    Recipients (rows) bid for columns (donors + 'no donor' options).
    Each free recipient picks the column with the best profit
    (benefit - price), raises its price by (best - second best + eps)
    and takes it; the previous owner becomes free and bids again.
    Prices only grow, so the algorithm always stops.

    benefit: n x k matrix (n <= k), benefit[i][j] = -cost[i][j].
    allowed: n x k boolean matrix, False means the pair is forbidden
             (similarity below threshold).

    Returns col_of_row: array of length n, column index for each recipient.
    """
    n, k = benefit.shape
    price = np.zeros(k)

    owner = np.full(k, -1)
    col_of_row = np.full(n, -1)
    free_recipients = list(range(n))

    while free_recipients:
        i = free_recipients.pop()
        val = np.where(allowed[i], benefit[i] - price, -np.inf)

        j1 = int(np.argmax(val))
        w1 = val[j1] 
        val[j1] = -np.inf
        w2 = val.max()

        if w2 == -np.inf:
            w2 = w1
        price[j1] += w1 - w2 + EPS

        last = owner[j1]

        if last != -1:
            col_of_row[last] = -1
            free_recipients.append(last)

        owner[j1] = i
        col_of_row[i] = j1

    return col_of_row


def solve(similarity, threshold):
    """
    Best assignment of donors to recipients via the auction algorithm
    """
    cost = build_cost(similarity, threshold)
    allowed = np.isfinite(cost)
    benefit = -cost
    col_of_row = auction_algorithm(benefit, allowed)

    return decode(col_of_row, similarity)
