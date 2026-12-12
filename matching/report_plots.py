"""
Figures and tables for the report: running time, quality of the greedy
algorithm and the effect of eps on the auction algorithm.

Run from the project root (takes a few minutes because of n = 2000):
    python -m matching.report_plots
    python -m matching.report_plots --sizes 10 100 500 --repeats 1   # quick check

Saves to report/figures/:
    time.png, greedy_gap.png, auction_eps.png  - figures
    time.csv, auction_eps.csv                  - the same numbers as tables
"""

import argparse
import csv
import os
import time

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from matching import auction_algorithm
from matching.benchmark import SOLVERS, run_benchmark
from matching.common import build_cost, get_random_similarity_matrix
from scipy.optimize import linear_sum_assignment

OUT_DIR = os.path.join("report", "figures")
DEFAULT_SIZES = [10, 50, 100, 200, 500, 1000, 2000]
BIG_N = 1000  # from this size every algorithm is run once instead of `repeats` times
THRESHOLD = 60

# --- colour per algorithm
COLORS = {
    "Hungarian": "#257de0",  # blue
    "Auction": "#f47230",  # orange
    "Greedy": "#00b894",  # aqua
    "scipy": "#85008a",  # pink
}
MARKERS = {"Hungarian": "o", "Auction": "s", "Greedy": "^", "scipy": "D"}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "legend.labelcolor": INK_2,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def seconds(value, _pos=None):
    """Readable time tick: 1 ms, 0.1 s, 10 s."""
    if value < 1:
        ms = value * 1000
        return f"{ms:g} ms"

    return f"{value:g} s"


def save(fig, name):
    """Saves a figure to OUT_DIR and closes it."""

    path = os.path.join(OUT_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)


def write_csv(rows, name):
    """Saves a list of dicts as a CSV table."""
    path = os.path.join(OUT_DIR, name)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("saved", path)


# ---------------------------------------------------------------------------
# 1. running time
# ---------------------------------------------------------------------------
def plot_time(rows):
    """Time vs n for every algorithm, log scale, names at the line ends."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))

    for name in SOLVERS:
        own = [r for r in rows if r["solver"] == name]
        xs = [r["n"] for r in own]
        ys = [r["time"] for r in own]
        ax.plot(
            xs,
            ys,
            color=COLORS[name],
            linewidth=2,
            marker=MARKERS[name],
            markersize=6,
            label=name,
        )

    sizes = sorted({r["n"] for r in rows})
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(seconds))
    ax.set_xticks(sizes)
    ax.set_xticks([], minor=True)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.set_xlabel("n - кількість реципієнтів (донорів m = 1.5*n)")
    ax.set_ylabel("час виконання (лог. шкала)")
    ax.set_title(
        "Час роботи алгоритмів призначення", loc="left", color=INK, fontsize=12
    )
    ax.legend(loc="upper left")

    save(fig, "time.png")


# ---------------------------------------------------------------------------
# 2. greedy quality
# ---------------------------------------------------------------------------
def plot_greedy_gap(rows):
    """How many % the greedy total is worse than the optimum, for every n."""
    own = [r for r in rows if r["solver"] == "Greedy"]
    labels = [str(r["n"]) for r in own]
    gaps = [r["gap"] for r in own]

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bars = ax.bar(labels, gaps, width=0.6, color=COLORS["Greedy"])

    for bar, gap in zip(bars, gaps):
        ax.annotate(
            f"{gap:.2f}%",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=INK,
            fontsize=9,
        )

    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(gaps) * 1.2 if max(gaps) > 0 else 1)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}%"))
    ax.set_xlabel("n — кількість реципієнтів")
    ax.set_ylabel("втрата сумарної схожості")
    ax.set_title(
        "Наскільки Greedy алгоритм гірший за оптимум",
        loc="left",
        color=INK,
        fontsize=12,
    )
    save(fig, "greedy_gap.png")


# ---------------------------------------------------------------------------
# 3. eps of the auction algorithm
# ---------------------------------------------------------------------------
def eps_experiment(n=500, eps_values=None, repeats=3):
    """Time and quality of the auction algorithm for different eps."""
    if eps_values is None:
        eps_values = [1e-4, 1e-3, 1 / (n + 1), 1e-2, 0.1, 1, 5, 20]

    similarity = get_random_similarity_matrix(n, int(1.5 * n))
    cost = build_cost(similarity, THRESHOLD)
    rows_idx, cols_idx = linear_sum_assignment(cost)
    optimum = 100 * n - cost[rows_idx, cols_idx].sum()

    rows = []

    for eps in sorted(eps_values):
        best = float("inf")

        for _ in range(repeats):
            start = time.perf_counter()
            result = auction_algorithm.solve(similarity, THRESHOLD, eps=eps)
            best = min(best, time.perf_counter() - start)

        gap = 100 * (optimum - result["total"]) / optimum
        rows.append(
            {"n": n, "eps": eps, "time": best, "total": result["total"], "gap": gap}
        )

        print(f"eps={eps:<10.4g} {best:.4f} s   gap {gap:.3f}%", flush=True)
    return rows


def plot_eps(rows):
    """Two small charts side by side: time vs eps and loss vs eps."""
    n = rows[0]["n"]
    xs = [r["eps"] for r in rows]
    fig, (ax_t, ax_g) = plt.subplots(1, 2, figsize=(9, 3.8))

    for ax in (ax_t, ax_g):
        ax.set_xscale("log")
        ax.axvline(1 / n, color=INK_2, linewidth=1, linestyle="--")
        ax.set_xlabel("eps (лог. шкала)")

    ax_t.plot(
        xs,
        [r["time"] for r in rows],
        color=COLORS["Auction"],
        linewidth=2,
        marker=MARKERS["Auction"],
        markersize=6,
    )
    ax_t.set_ylim(0, max(r["time"] for r in rows) * 1.2)
    ax_t.yaxis.set_major_formatter(FuncFormatter(seconds))
    ax_t.set_ylabel("час виконання")
    ax_t.set_title("Час", loc="left", color=INK)

    ax_g.plot(
        xs,
        [r["gap"] for r in rows],
        color=COLORS["Auction"],
        linewidth=2,
        marker=MARKERS["Auction"],
        markersize=6,
    )
    ax_g.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}%"))
    ax_g.set_ylabel("втрата відносно оптимуму")
    ax_g.set_title("Точність", loc="left", color=INK)
    ax_g.annotate(
        "eps = 1/n",
        (1 / n, ax_g.get_ylim()[1]),
        xytext=(4, -12),
        textcoords="offset points",
        color=INK_2,
        fontsize=9,
    )

    fig.suptitle(
        f"Аукціонний алгоритм: вплив eps (n = {n})",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=12,
    )
    fig.tight_layout()
    save(fig, "auction_eps.png")


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--big-n",
        type=int,
        default=BIG_N,
        help="sizes from this n are measured once (own Hungarian is slow)",
    )
    parser.add_argument("--eps-n", type=int, default=500)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    small = [n for n in args.sizes if n < args.big_n]
    big = [n for n in args.sizes if n >= args.big_n]
    rows = run_benchmark(small, THRESHOLD, args.repeats) if small else []
    if big:
        rows += run_benchmark(big, THRESHOLD, repeats=1)
    write_csv(rows, "time.csv")
    plot_time(rows)
    plot_greedy_gap(rows)

    print()
    eps_rows = eps_experiment(n=args.eps_n, repeats=args.repeats)
    write_csv(eps_rows, "auction_eps.csv")
    plot_eps(eps_rows)


if __name__ == "__main__":
    main()
