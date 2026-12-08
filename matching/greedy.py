"""Code that implements greedy algorithm"""

from matching.common import build_cost, decode


def greedy(cost):
    """
    Greedy algorithm: repeatedly takes the cheapest pair whose
    recipient and donor (column) are both still free.

    Returns col_of_row: column index of cost matrix for each row.
    """
    n = len(cost)
    m = len(cost[0])

    pairs = [(cost[i][j], i, j) for i in range(n) for j in range(m)]
    pairs.sort()

    used_recipients = set()
    used_donors = set()
    col_of_row = [None] * n

    for _, recipient, donor in pairs:
        if recipient in used_recipients or donor in used_donors:
            continue

        col_of_row[recipient] = donor

        used_donors.add(donor)
        used_recipients.add(recipient)

        if len(used_recipients) == n:
            break

    return col_of_row


def solve(similarity, threshold):
    """
    Greedy assignment of donors to recipients.
    Same interface and result format as hungarian solve().
    """
    return decode(greedy(build_cost(similarity, threshold)), similarity)
