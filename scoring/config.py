"""Settings for the compatibility score."""

# Importance of each locus: DR matters most for transplants, then B, then A.
WEIGHTS = {"A": 1, "B": 2, "DRB1": 3}

FULL_MATCH = 2     # A*02:01 vs A*02:01
GROUP_MATCH = 1    # A*02:01 vs A*02:05
NO_MATCH = 0       # A*02:01 vs A*24:02
