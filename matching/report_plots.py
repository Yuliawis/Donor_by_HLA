"""
Figures and tables for the report: running time, quality of the greedy
algorithm and the effect of eps on the auction algorithm.

Run from the project root (takes a few minutes because of n = 2000):
    python -m matching.report_plots
    python -m matching.report_plots --sizes 10 100 500 --repeats 1   # quick check

Saves to report/figures/:
    time.png, greedy_gap.png, auction_eps.png, threshold.png  - figures
    algo_hungarian.png, algo_auction.png,
    algo_greedy.png, algo_scipy.png              - one figure per algorithm
    murty.png                                    - Murty: time vs k, loss of i-th assignment
    time.csv, auction_eps.csv, threshold.csv,
    murty_time.csv, murty_loss.csv               - the same numbers as tables
"""

import argparse
import csv
import os
import time

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from matching import auction_algorithm, murty_algorithm
from matching.benchmark import SOLVERS, run_benchmark
from matching.common import build_cost, get_random_similarity_matrix
from scipy.optimize import linear_sum_assignment

OUT_DIR = os.path.join("report", "figures")
DEFAULT_SIZES = [10, 50, 100, 200, 500, 1000, 2000]
BIG_N = 1000  # from this size every algorithm is run once instead of `repeats` times
THRESHOLD = 50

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


# ---------------------------------------------------------------------------
# 4. one figure per algorithm: time and quality vs n
# ---------------------------------------------------------------------------
FILE_NAMES = {"Hungarian": "hungarian", "Auction": "auction", "Greedy": "greedy", "scipy": "scipy"}


def plot_per_algorithm(rows):
    """For every algorithm: two small charts side by side, time vs n and loss vs n."""
    sizes = sorted({r["n"] for r in rows})
    max_gap = max(r["gap"] for r in rows)

    for name in SOLVERS:
        own = [r for r in rows if r["solver"] == name]
        xs = [r["n"] for r in own]
        fig, (ax_t, ax_g) = plt.subplots(1, 2, figsize=(9, 3.8))

        for ax in (ax_t, ax_g):
            ax.set_xscale("log")
            ax.set_xticks(sizes)
            ax.set_xticks([], minor=True)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
            ax.set_xlabel("n - кількість реципієнтів")

        ax_t.plot(xs, [r["time"] for r in own], color=COLORS[name],
                  linewidth=2, marker=MARKERS[name], markersize=6)
        ax_t.set_yscale("log")
        ax_t.yaxis.set_major_formatter(FuncFormatter(seconds))
        ax_t.set_ylabel("час виконання (лог. шкала)")
        ax_t.set_title("Час", loc="left", color=INK)

        ax_g.plot(xs, [r["gap"] for r in own], color=COLORS[name],
                  linewidth=2, marker=MARKERS[name], markersize=6)
        # the same y scale for every algorithm, so the figures can be compared
        ax_g.set_ylim(-0.03 * max_gap, max_gap * 1.15)
        ax_g.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}%"))
        ax_g.set_ylabel("втрата відносно оптимуму")
        ax_g.set_title("Точність", loc="left", color=INK)

        fig.suptitle(f"{name}: час і точність залежно від n (поріг {THRESHOLD}%)",
                     x=0.01, ha="left", color=INK, fontsize=12)
        fig.tight_layout()
        save(fig, f"algo_{FILE_NAMES[name]}.png")


# ---------------------------------------------------------------------------
# 5. effect of the threshold on every algorithm
# ---------------------------------------------------------------------------
def threshold_experiment(n=500, thresholds=(40, 50, 60, 70, 80, 90), repeats=3):
    """Time and quality of every algorithm for different thresholds."""
    rows = []
    for threshold in thresholds:
        print(f"\nthreshold {threshold}%")
        for row in run_benchmark([n], threshold, repeats):
            rows.append({"threshold": threshold, **row})
    return rows


def plot_threshold(rows):
    """Two small charts side by side: time vs threshold and loss vs threshold."""
    n = rows[0]["n"]
    fig, (ax_t, ax_g) = plt.subplots(1, 2, figsize=(9, 4))

    for name in SOLVERS:
        own = [r for r in rows if r["solver"] == name]
        xs = [r["threshold"] for r in own]
        style = {"color": COLORS[name], "linewidth": 2, "marker": MARKERS[name],
                 "markersize": 6, "label": name}
        ax_t.plot(xs, [r["time"] for r in own], **style)
        ax_g.plot(xs, [r["gap"] for r in own], **style)

    for ax in (ax_t, ax_g):
        ax.set_xticks(sorted({r["threshold"] for r in rows}))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}%"))
        ax.set_xlabel("поріг сумісності")

    ax_t.set_ylim(0, max(r["time"] for r in rows) * 1.15)
    ax_t.yaxis.set_major_formatter(FuncFormatter(seconds))
    ax_t.set_ylabel("час виконання")
    ax_t.set_title("Час", loc="left", color=INK)
    ax_t.legend(loc="upper right", fontsize=9)

    ax_g.set_ylim(bottom=-0.05 * max(r["gap"] for r in rows) - 0.01)
    ax_g.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}%"))
    ax_g.set_ylabel("втрата відносно оптимуму")
    ax_g.set_title("Точність", loc="left", color=INK)
    ax_g.annotate("Hungarian, Auction, scipy: 0%\n(лінії збігаються)",
                  (0.03, 0.95), xycoords="axes fraction", va="top",
                  color=INK_2, fontsize=9)

    fig.suptitle(f"Вплив порогу сумісності на всі алгоритми (n = {n})",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, "threshold.png")


# ---------------------------------------------------------------------------
# 6. Murty: k best assignments
# ---------------------------------------------------------------------------
# Murty's series are sizes n (ordered), so they use one blue ramp, light -> dark
MURTY_COLORS = ["#84b9f3", "#257de0", "#0e3d7e"]
MURTY_MARKERS = ["o", "s", "D"]


def murty_experiment(sizes=(20, 50, 100), ks=(1, 5, 10, 20, 50)):
    """
    For every n: time of k_best() for different k, and how much worse
    the i-th assignment is than the best one (i = 1..max k).
    """
    time_rows, loss_rows = [], []
    for n in sizes:
        similarity = get_random_similarity_matrix(n, int(1.5 * n))
        for k in ks:
            start = time.perf_counter()
            result = murty_algorithm.k_best(similarity, k, THRESHOLD)
            t = time.perf_counter() - start
            time_rows.append({"n": n, "k": k, "time": t, "found": len(result)})
            print(f"Murty n={n:4d} k={k:3d}  {t:8.3f} s", flush=True)

        best = result[0]["total"]  # result of the largest k
        for i, assignment in enumerate(result, start=1):
            loss = 100 * (best - assignment["total"]) / best if best else 0.0
            loss_rows.append({"n": n, "i": i, "total": assignment["total"], "loss": loss})
    return time_rows, loss_rows


def plot_murty(time_rows, loss_rows):
    """Two small charts side by side: time vs k and loss of the i-th assignment."""
    sizes = sorted({r["n"] for r in time_rows})
    fig, (ax_t, ax_g) = plt.subplots(1, 2, figsize=(9, 4))

    for n, color, marker in zip(sizes, MURTY_COLORS, MURTY_MARKERS):
        own_t = [r for r in time_rows if r["n"] == n]
        ax_t.plot([r["k"] for r in own_t], [r["time"] for r in own_t], color=color,
                  linewidth=2, marker=marker, markersize=6, label=f"n = {n}")
        own_l = [r for r in loss_rows if r["n"] == n]
        ax_g.plot([r["i"] for r in own_l], [r["loss"] for r in own_l], color=color,
                  linewidth=2, drawstyle="steps-post", label=f"n = {n}")

    ax_t.set_xticks(sorted({r["k"] for r in time_rows}))
    ax_t.set_yscale("log")
    ax_t.yaxis.set_major_formatter(FuncFormatter(seconds))
    ax_t.set_xlabel("k - скільки найкращих розподілів шукаємо")
    ax_t.set_ylabel("час виконання (лог. шкала)")
    ax_t.set_title("Час", loc="left", color=INK)
    ax_t.legend(loc="lower right", fontsize=9)

    max_loss = max(r["loss"] for r in loss_rows)
    ax_g.set_ylim(-0.05 * max(max_loss, 0.1), max(max_loss, 0.1) * 1.2)
    ax_g.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}%"))
    ax_g.set_xlabel("i - номер розподілу (1 = найкращий)")
    ax_g.set_ylabel("втрата відносно найкращого")
    ax_g.set_title("Наскільки гірші наступні розподіли", loc="left", color=INK)
    ax_g.legend(loc="center right", fontsize=9)
    zero = [n for n in sizes
            if all(r["loss"] == 0 for r in loss_rows if r["n"] == n)]
    if len(zero) > 1:
        names = ", ".join(f"n = {n}" for n in zero)
        ax_g.annotate(f"{names}: 0% (лінії збігаються)", (0.97, 0.06),
                      xycoords="axes fraction", ha="right", color=INK_2, fontsize=9)

    fig.suptitle(f"Алгоритм Мерті: k найкращих розподілів (поріг {THRESHOLD}%)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, "murty.png")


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
    plot_per_algorithm(rows)

    print()
    eps_rows = eps_experiment(n=args.eps_n, repeats=args.repeats)
    write_csv(eps_rows, "auction_eps.csv")
    plot_eps(eps_rows)

    threshold_rows = threshold_experiment(n=args.eps_n, repeats=args.repeats)
    write_csv(threshold_rows, "threshold.csv")
    plot_threshold(threshold_rows)

    print()
    murty_time, murty_loss = murty_experiment()
    write_csv(murty_time, "murty_time.csv")
    write_csv(murty_loss, "murty_loss.csv")
    plot_murty(murty_time, murty_loss)


if __name__ == "__main__":
    main()
