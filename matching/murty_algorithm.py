"""Murty algorithm: k best assignments and backup donors (temp version)"""

import numpy as np
from matching.hungarian_algorithm import solve
from matching.common import get_random_similarity_matrix


# ===> USE THIS <===
def k_best(similarity, k, threshold):
    """
    k best assignments of donors to recipients, in order from best to worst.
    Current temp version: returns only the best one (real Murty is not ready yet!).

    similarity: n x m similarity matrix (0-100), rows = recipients, columns = donors.
    k: how many assignments to find.
    threshold: minimum similarity to make a pair (e.g. 60%).

    Returns a list of up to k dicts, each in the same format as solve().
    """
    # k is ignored for now
    return [solve(similarity, threshold)]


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

    Current temp version: just the most similar allowed donors from the recipient's row
    (for now, does not check if the donor is needed by someone else,
    but will be fixed with real Murty).
    """
    similarity = np.asarray(similarity, dtype=float)
    main_donors = solve(similarity, threshold)["pairs"]

    result = []
    for i, row in enumerate(similarity):
        best_first = np.argsort(row)[::-1]
        donors = [
            (int(j), float(row[j]))
            for j in best_first
            if row[j] >= threshold and j != main_donors[i]
        ]
        result.append(donors[:n_backups])
    return result


def main():
    """A showcase."""
    similarity = np.array([[90, 85, 10], [88, 20, 15], [30, 70, 60]])
    print(k_best(similarity, k=5, threshold=60))
    print(backups(similarity, k=10, threshold=60))

    print(
        "\nrecipient N - backups [(Ndonor_2, Nsimilarity_2), (Ndonor_3, Nsimilarity_3), ...]"
    )
    similarity = get_random_similarity_matrix(5, 8)  # u can specify a seed for testing
    for recipient, donors in enumerate(backups(similarity, k=10, threshold=60)):
        print(f"recipient {recipient} - backups {donors}")


if __name__ == "__main__":
    main()
