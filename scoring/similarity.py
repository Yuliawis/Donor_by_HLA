"""Compatibility of recipients and donors by HLA alleles"""

import numpy as np
from scoring.config import WEIGHTS, FULL_MATCH, GROUP_MATCH, NO_MATCH, BLOOD, FORBIDDEN


def allele_score(a, b):
    """
    Compares two alleles by the first two fields, e.g. "A*02:01".

    Returns 2 if group and protein match, 1 if only the group matches, else 0.
    A null allele (suffix N) makes no protein, so it never matches.
    """
    if a.endswith("N") or b.endswith("N"):
        return NO_MATCH

    a = a.rstrip("LSCAQ")
    b = b.rstrip("LSCAQ")

    a = a.split("*")[1].split(":")
    b = b.split("*")[1].split(":")

    if a[0] != b[0]:
        return NO_MATCH
    if len(a) > 1 and len(b) > 1 and a[1] == b[1]:
        return FULL_MATCH
    return GROUP_MATCH


def locus_score(recipient, donor):
    """
    Score of one locus (0..4). Each person has 2 alleles, so we try
    both ways to pair them and take the better one.
    """
    if not recipient or not donor:
        return 0
    if len(recipient) == 1:
        recipient = recipient * 2   # homozygous written once: ["A*02:01"]
    if len(donor) == 1:
        donor = donor * 2

    straight = allele_score(recipient[0], donor[0]) + allele_score(recipient[1], donor[1])
    crossed = allele_score(recipient[0], donor[1]) + allele_score(recipient[1], donor[0])
    return max(straight, crossed)


def hla_of(person):
    """Alleles of a person: works for {"A": [...], ...} and {"hla": {"A": [...], ...}}."""
    return person.get("hla", person)


def compatibility(recipient, donor, weights=WEIGHTS):
    """
    Weighted compatibility of two people in percent (0-100).

    recipient, donor: dicts like {"blood_type": "A", "hla": {"A": ["A*02:01", "A*24:02"], "B": [...], "DRB1": [...]}}.
    """
    score = 0
    max_score = 0

    for locus, weight in weights.items():
        score += weight * locus_score(hla_of(recipient).get(locus), hla_of(donor).get(locus))
        max_score += weight * 2 * FULL_MATCH

    return 100 * score / max_score


def blood_ok(recipient, donor):
    """True if the donor's blood group fits the recipient. Unknown groups are not checked."""
    r = recipient.get("blood_type")
    d = donor.get("blood_type")
    if not r or not d:
        return True
    return r in BLOOD[d]


# ===> USE THIS <===
def similarity_matrix(recipients, donors, weights=WEIGHTS, check_blood=True):
    """
    n x m similarity matrix (0-100), rows = recipients, columns = donors.
    Pairs with incompatible blood groups get FORBIDDEN (-1).
    Can be passed straight to solve(similarity, threshold).
    """
    matrix = []
    for r in recipients:
        row = []
        for d in donors:
            if check_blood and not blood_ok(r, d):
                row.append(FORBIDDEN)
            else:
                row.append(compatibility(r, d, weights))
        matrix.append(row)
    return np.array(matrix)


def mismatches(recipient, donor):
    """Number of donor allele groups the recipient does not have, as "A-B-DR" (e.g. "1-0-0")."""
    result = []
    for locus in ["A", "B", "DRB1"]:
        r_groups = {a.split(":")[0] for a in hla_of(recipient).get(locus, []) if not a.endswith("N")}
        d_groups = {a.split(":")[0] for a in hla_of(donor).get(locus, []) if not a.endswith("N")}
        result.append(str(len(d_groups - r_groups)))
    return "-".join(result)


def main():
    """A showcase."""
    recipient = {"id": "R1", "blood_type": "A",
                 "hla": {"A": ["A*02:01", "A*24:02"], "B": ["B*07:02", "B*44:03"], "DRB1": ["DRB1*15:01", "DRB1*04:01"]}}
    donor_o = {"id": "D1", "blood_type": "O",
               "hla": {"A": ["A*02:01", "A*01:01"], "B": ["B*07:05", "B*44:03"], "DRB1": ["DRB1*15:01", "DRB1*04:01"]}}
    donor_b = {"id": "D2", "blood_type": "B", "hla": recipient["hla"]}

    print(f"compatibility: {compatibility(recipient, donor_o):.1f}%")
    print(f"mismatches A-B-DR: {mismatches(recipient, donor_o)}")
    print(similarity_matrix([recipient], [donor_o, donor_b]))  # D2 has blood group B -> -1


if __name__ == "__main__":
    main()
