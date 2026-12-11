"""
Checks for scoring. 
"""

from matching.common import is_valid
from matching.hungarian_algorithm import solve
from scoring.similarity import allele_score, compatibility, locus_score, mismatches, similarity_matrix


def check(name, got, expected):
    """Prints OK if the function returned what we expected."""
    if got == expected:
        print("OK     ", name)
        return True
    print("ERROR  ", name, "- got", got, "but expected", expected)
    return False


person = {"A": ["A*02:01", "A*24:02"], "B": ["B*07:02", "B*44:03"], "DRB1": ["DRB1*15:01", "DRB1*04:01"]}
other = {"A": ["A*01:01", "A*03:01"], "B": ["B*08:01", "B*35:01"], "DRB1": ["DRB1*01:01", "DRB1*03:01"]}

results = [
    # one allele
    check("full match = 2", allele_score("A*02:01", "A*02:01"), 2),
    check("same group = 1", allele_score("A*02:01", "A*02:05"), 1),
    check("different = 0", allele_score("A*02:01", "A*24:02"), 0),
    check("3rd field is ignored", allele_score("A*02:01:01", "A*02:01:05"), 2),
    check("null allele never matches", allele_score("A*02:01N", "A*02:01"), 0),
    check("suffix L still matches", allele_score("A*02:01L", "A*02:01"), 2),
    check("only group known = 1", allele_score("A*02", "A*02"), 1),

    # one locus
    check("crossed pairing is found", locus_score(["A*02:01", "A*24:02"], ["A*24:02", "A*02:01"]), 4),
    check("homozygous recipient", locus_score(["A*02:01", "A*02:01"], ["A*02:01", "A*03:01"]), 2),
    check("missing locus = 0", locus_score([], ["A*02:01", "A*03:01"]), 0),

    # percent
    check("same person = 100%", compatibility(person, person), 100),
    check("everything different = 0%", compatibility(person, other), 0),
    check("DR mismatch is worse than A mismatch",
          compatibility(person, {**person, "A": ["A*01:01", "A*24:02"]})
          > compatibility(person, {**person, "DRB1": ["DRB1*01:01", "DRB1*04:01"]}), True),

    # output
    check("A-B-DR", mismatches(person, {**person, "A": ["A*01:01", "A*24:02"]}), "1-0-0"),
    check("A-B-DR ignores null alleles", mismatches(person, {**person, "A": ["A*01:01N", "A*24:02"]}), "0-0-0"),
    check("matrix size", similarity_matrix([person], [person, other]).shape, (1, 2)),
]

# blood groups
def with_blood(p, blood):
    """The same person with a blood group, in the {"blood_type": ..., "hla": ...} format."""
    return {"blood_type": blood, "hla": p}


results.append(check("donor O -> recipient A allowed",
                     similarity_matrix([with_blood(person, "A")], [with_blood(person, "O")]).tolist(), [[100]]))
results.append(check("donor A -> recipient O forbidden",
                     similarity_matrix([with_blood(person, "O")], [with_blood(person, "A")]).tolist(), [[-1]]))
results.append(check("donor B -> recipient AB allowed",
                     similarity_matrix([with_blood(person, "AB")], [with_blood(person, "B")]).tolist(), [[100]]))
results.append(check("blood check can be turned off",
                     similarity_matrix([with_blood(person, "O")], [with_blood(person, "A")], check_blood=False).tolist(), [[100]]))
results.append(check("unknown blood group is not checked",
                     similarity_matrix([person], [with_blood(person, "A")]).tolist(), [[100]]))

# both person formats give the same result
results.append(check("{'hla': {...}} format works", compatibility(with_blood(person, "A"), with_blood(other, "A")),
                     compatibility(person, other)))
results.append(check("homozygous written once", locus_score(["A*02:01"], ["A*02:01", "A*02:01"]), 4))

# together with the Hungarian algorithm
similarity = similarity_matrix([person, other], [other, person])
result = solve(similarity, threshold=60)
results.append(check("solve() takes our matrix", is_valid(result, similarity, 60), True))
results.append(check("each recipient gets the same person", result["pairs"], [1, 0]))

print(f"\nPassed {results.count(True)} of {len(results)}")
