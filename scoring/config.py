"""Settings for the compatibility score."""

# Importance of each locus: DR matters most for transplants, then B, then A.
WEIGHTS = {"A": 1, "B": 2, "DRB1": 3}

FULL_MATCH = 2     # A*02:01 vs A*02:01
GROUP_MATCH = 1    # A*02:01 vs A*02:05
NO_MATCH = 0       # A*02:01 vs A*24:02

# Blood groups: donor -> recipients who can get an organ from this donor.
BLOOD = {
    "O": ["O", "A", "B", "AB"],
    "A": ["A", "AB"],
    "B": ["B", "AB"],
    "AB": ["AB"],
}

# Similarity of a pair that is impossible (blood groups do not match).
# It is below any threshold, so the matching algorithms never choose it.
FORBIDDEN = -1
