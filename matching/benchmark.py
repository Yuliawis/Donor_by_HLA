"""
Benchmark of matching algorithms: running time and quality for different n.

Run from the project root:
    python -m matching.benchmark
    python -m matching.benchmark --sizes 10 100 500 --repeats 5
"""

import argparse
import time

import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

from matching import auction_algorithm, greedy, hungarian_algorithm
from matching.common import build_cost, decode, get_random_similarity_matrix, is_valid


def scipy_solve(similarity, threshold):
    """Reference solution: scipy.optimize.linear_sum_assignment."""
    _, col_of_row = linear_sum_assignment(build_cost(similarity, threshold))
    return decode(col_of_row, similarity)


SOLVERS = {
    "Hungarian": hungarian_algorithm.solve,
    "Auction": auction_algorithm.solve,
    "Greedy": greedy.solve,
    "scipy": scipy_solve,
}

DEFAULT_SIZES = [10, 50, 100, 200, 500, 1000]
DONORS_PER_RECIPIENT = 1.5  # m = 1.5 * n
THRESHOLD = 60


def measure(solve, similarity, threshold, repeats):
    """Runs solve() `repeats` times; returns (best time in seconds, result)."""
    best = float("inf")
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = solve(similarity, threshold)
        best = min(best, time.perf_counter() - start)
    return best, result


def run_benchmark(sizes=DEFAULT_SIZES, threshold=THRESHOLD, repeats=3, seed=67):
    """
    Measures every solver on random n x (1.5 n) similarity matrices.

    Returns a list of rows:
    {"n", "m", "solver", "time", "total", "gap", "valid"},
    where gap = how many % the total is worse than scipy's optimum.
    """
    rows = []
    for n in sizes:
        m = int(DONORS_PER_RECIPIENT * n)

        similarity = get_random_similarity_matrix(n, m, seed=seed)
        optimum = scipy_solve(similarity, threshold)["total"]

        for name, solve in SOLVERS.items():
            t, result = measure(solve, similarity, threshold, repeats)
            gap = 100 * (optimum - result["total"]) / optimum if optimum else 0.0

            rows.append(
                {
                    "n": n,
                    "m": m,
                    "solver": name,
                    "time": t,
                    "total": result["total"],
                    "gap": gap,
                    "valid": is_valid(result, similarity, threshold),
                }
            )

            print(
                f"n={n:5d}  {name:10s} {t:9.4f} s   total {result['total']:10.0f}"
                f"   gap {gap:5.2f}%   valid={rows[-1]['valid']}",
                flush=True,
            )

    return rows


def plot(rows, threshold=THRESHOLD, path="benchmark.png"):
    """Saves a time-vs-n plot (log scale) for every solver."""
    plt.figure(figsize=(8, 5))

    for name in SOLVERS:
        own = [r for r in rows if r["solver"] == name]
        plt.plot(
            [r["n"] for r in own], [r["time"] for r in own], marker="o", label=name
        )

    plt.xlabel(f"n (recipients), m = {DONORS_PER_RECIPIENT} n")
    plt.ylabel("time, s (log scale)")
    plt.yscale("log")
    plt.title(f"Matching algorithms: running time (threshold {threshold:g}%)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)

    print(f"\nplot saved to {path}")


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--out", default="benchmark.png")
    args = parser.parse_args()

    rows = run_benchmark(args.sizes, args.threshold, args.repeats)
    plot(rows, args.threshold, args.out)


if __name__ == "__main__":
    main()
