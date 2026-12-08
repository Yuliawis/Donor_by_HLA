"""Code that implements greedy algorithm"""


def greedy(cost):
    """
    Greedy algorithm
    """
    n = len(cost)
    m = len(cost[0])

    pairs = [(cost[i][j], i, j) for i in range(n) for j in range(m)]
    pairs.sort()

    used_recipients = set()
    used_donors = set()
    matched = []

    total = 0

    for c, recipient, donor in pairs:
        if recipient in used_recipients or donor in used_donors:
            continue

        matched.append((recipient, donor))

        used_donors.add(donor)
        used_recipients.add(recipient)

        total += c

        if len(used_recipients) == n:
            break

    return matched, total
