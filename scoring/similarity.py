"""Compatibility of recipients and donors by HLA alleles"""

import numpy as np
from scoring.config import WEIGHTS, FULL_MATCH, GROUP_MATCH, NO_MATCH


def allele_score(a, b):
    """
    Compares two alleles by the first two fields, e.g. "A*02:01".

    Returns 2 if group and protein match, 1 if only the group matches, else 0.
    A null allele (suffix N) makes no protein, so it never matches.
    """
    if a.endswith("N") or b.endswith("N"):
        return NO_MATCH

    a = a.rstrip("LSCAQ")  # other suffixes only change how much protein is made
    b = b.rstrip("LSCAQ")

    a = a.split("*")[1].split(":")
    b = b.split("*")[1].split(":")

    if a[0] != b[0]:
        return NO_MATCH
    if a[:2] == b[:2]:
        return FULL_MATCH
    return GROUP_MATCH


def locus_score(recipient, donor):
    """
    Score of one locus (0..4). Each person has 2 alleles, so we try
    both ways to pair them and take the better one.
    """
    if not recipient or not donor:
        return 0

    straight = allele_score(recipient[0], donor[0]) + allele_score(recipient[1], donor[1])
    crossed = allele_score(recipient[0], donor[1]) + allele_score(recipient[1], donor[0])
    return max(straight, crossed)


def compatibility(recipient, donor, weights=WEIGHTS):
    """
    Weighted compatibility of two people in percent (0-100).

    recipient, donor: dicts like {"A": ["A*02:01", "A*24:02"], "B": [...], "DRB1": [...]}.
    """
    score = 0
    max_score = 0

    for locus, weight in weights.items():
        score += weight * locus_score(recipient.get(locus), donor.get(locus))
        max_score += weight * 2 * FULL_MATCH

    return 100 * score / max_score


# ===> USE THIS <===
def similarity_matrix(recipients, donors, weights=WEIGHTS):
    """
    n x m similarity matrix (0-100), rows = recipients, columns = donors.
    Can be passed straight to solve(similarity, threshold).
    """
    return np.array([[compatibility(r, d, weights) for d in donors] for r in recipients])


def mismatches(recipient, donor):
    """Number of donor allele groups the recipient does not have, as "A-B-DR" (e.g. "1-0-0")."""
    result = []
    for locus in ["A", "B", "DRB1"]:
        r_groups = {a.split(":")[0] for a in recipient.get(locus, [])}
        d_groups = {a.split(":")[0] for a in donor.get(locus, [])}
        result.append(str(len(d_groups - r_groups)))
    return "-".join(result)


def main():
    """A showcase."""
    recipient = {"A": ["A*02:01", "A*24:02"], "B": ["B*07:02", "B*44:03"], "DRB1": ["DRB1*15:01", "DRB1*04:01"]}
    donor = {"A": ["A*02:01", "A*01:01"], "B": ["B*07:05", "B*44:03"], "DRB1": ["DRB1*15:01", "DRB1*04:01"]}

    print(f"compatibility: {compatibility(recipient, donor):.1f}%")
    print(f"mismatches A-B-DR: {mismatches(recipient, donor)}")
    print(similarity_matrix([recipient, donor], [recipient, donor]))


if __name__ == "__main__":
    main()
