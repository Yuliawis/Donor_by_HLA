"""
The layer between the interface (app.py, cli.py) and the team modules.

Notation used everywhere below:
    S          - similarity matrix N x M (recipients x donors), FORBIDDEN (-1) = blood groups do not fit
    i, j       - recipient index (row of S) and donor index (column of S)
    pairs      - list of chosen pairs [(i, j), ...]
    owner      - {j: i}: which recipient got donor j
    blood      - dict from blood_context(), adds blood-group details to explanations (or None)
"""

import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import plotly.graph_objects as go
except ImportError:  # the terminal CLI (cli.py) works without plotly
    go = None

try:
    import streamlit as st

    cache_data = st.cache_data(show_spinner=False)
    cache_resource = st.cache_resource(show_spinner=False)
except ImportError:  # the terminal CLI (cli.py) works without streamlit: no caching
    cache_data = cache_resource = lambda func: func

from data_prep.generator import PRESETS, generate_people, load_frequencies, make_person
from data_prep.person import Person, PersonError
from matching import auction_algorithm, greedy, hungarian_algorithm
from matching.common import build_cost, decode, is_valid
from matching.murty_algorithm import backups, k_best
from scoring.config import BLOOD, FORBIDDEN, FULL_MATCH, GROUP_MATCH, NO_MATCH, WEIGHTS
from scoring.similarity import allele_score, hla_of, locus_score, mismatches, similarity_matrix

LOCI = ["A", "B", "DRB1"]
LOCUS_LABEL = {"A": "A", "B": "B", "DRB1": "DR"}
MAX_LOCUS_POINTS = 2 * FULL_MATCH
METHODS = {"hungarian": "Угорський", "auction": "Аукціонний", "greedy": "Жадібний"}
SOLVERS = {
    "hungarian": hungarian_algorithm.solve,
    "auction": auction_algorithm.solve,
    "greedy": greedy.solve,
}
TOLERANCE = 1e-9
DATASETS_FOLDER = Path(__file__).parent / "data_prep" / "datasets"
REPORT_FOLDER = Path(__file__).parent / "report" / "figures"


# ================================================================ data
def available_presets():
    "Ready datasets that exist on disk: {name: (n_recipients, n_donors, seed)}"
    return {
        name: config
        for name, config in PRESETS.items()
        if (DATASETS_FOLDER / f"{name}.json").exists()
    }


def split_people(people):
    "Person objects -> (recipients, donors) as dicts, split by the first letter of id (R / D)"
    recipients = [p.to_dict() for p in people if p.id.startswith("R")]
    donors = [p.to_dict() for p in people if p.id.startswith("D")]
    if len(recipients) + len(donors) != len(people):
        raise ValueError("id кожної людини має починатися з R (реципієнт) або D (донор)")
    if not recipients or not donors:
        raise ValueError("потрібен хоча б один реципієнт і один донор")
    return recipients, donors


def people_from_bytes(raw):
    "Content of a JSON file -> (recipients, donors). Raises ValueError with a clear message."
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"це не коректний JSON ({error})") from None
    if not isinstance(data, list):
        raise ValueError(
            'очікується список людей: [{"id": ..., "blood_type": ..., "hla": {...}}, ...]'
        )
    people, seen = [], set()
    for number, item in enumerate(data, start=1):
        try:
            person = Person.from_dict(item)
        except PersonError as error:
            raise ValueError(f"запис №{number}: {error}") from None
        if person.id in seen:
            raise ValueError(f"запис №{number}: id {person.id} повторюється")
        seen.add(person.id)
        people.append(person)
    return split_people(people)


@cache_data
def preset_data(name):
    "Ready dataset from data_prep/datasets -> (recipients, donors)"
    return people_from_bytes((DATASETS_FOLDER / f"{name}.json").read_bytes())


@cache_resource
def frequencies():
    "AFND frequency tables (data_prep/frequencies)"
    return load_frequencies()


@cache_data
def generate_data(n_recipients, n_donors, seed, missing_rate=0.0):
    "Synthetic recipients and donors from data_prep.generator"
    return split_people(
        generate_people(n_recipients, n_donors, seed, frequencies(), missing_rate)
    )


def new_donor(number, seed, missing_rate=0.0):
    "One new random donor NEW<number> for the scenarios tab"
    rng = random.Random(seed)
    return make_person(rng, f"NEW{number}", frequencies(), missing_rate).to_dict()


def people_to_json(people):
    "List of person dicts -> JSON bytes (same format as data_prep.person.save_people)"
    lines = ["  " + json.dumps(person, ensure_ascii=False) for person in people]
    return ("[\n" + ",\n".join(lines) + "\n]\n").encode("utf-8")


def effective_weights(weights):
    "Locus weights; if all of them are zero, fall back to scoring.config.WEIGHTS"
    result = {locus: float(weights.get(locus, 0.0)) for locus in LOCI}
    return result if sum(result.values()) > 0 else dict(WEIGHTS)


# ================================================================ how to show a person
def short_hla(person):
    "A-B-DR in a compact form: 02:01/24:02 · 07:02/44:03 · 15:01/04:01 (— = locus is missing)"
    cells = []
    for locus in LOCI:
        alleles = hla_of(person).get(locus) or []
        cells.append("/".join(a.split("*")[-1] for a in alleles) or "—")
    return " · ".join(cells)


def blood_label(person):
    return person.get("blood_type") or "?"


def donor_types_for(recipient_type):
    "Donor blood groups that fit a recipient group (all of them if the group is unknown)"
    if not recipient_type:
        return list(BLOOD)
    return [donor_type for donor_type, fits in BLOOD.items() if recipient_type in fits]


MARK = {
    FULL_MATCH: f"✓✓ {FULL_MATCH}",
    GROUP_MATCH: f"✓ {GROUP_MATCH} (група)",
    NO_MATCH: f"✗ {NO_MATCH}",
}


def _two_alleles(alleles):
    "A homozygous locus written as one allele counts as two equal ones"
    alleles = list(alleles or [])
    return alleles * 2 if len(alleles) == 1 else alleles


def breakdown(recipient, donor, weights):
    "Per-locus and per-allele breakdown of a pair similarity (HLA only, blood is shown separately)"
    weights = effective_weights(weights)
    rows = []
    for locus in LOCI:
        r = _two_alleles(hla_of(recipient).get(locus))
        d = _two_alleles(hla_of(donor).get(locus))
        if len(r) == 2 and len(d) == 2:
            # alleles can be paired straight (r0-d0, r1-d1) or crossed (r0-d1, r1-d0): take the better
            straight = allele_score(r[0], d[0]) + allele_score(r[1], d[1])
            crossed = allele_score(r[0], d[1]) + allele_score(r[1], d[0])
            order = [(0, 0), (1, 1)] if straight >= crossed else [(0, 1), (1, 0)]
            matching = "   ".join(
                f"{r[a]} ↔ {d[b]}: {MARK[allele_score(r[a], d[b])]}" for a, b in order
            )
        else:
            matching = "локус не типізовано: 0 балів"
        points = locus_score(r, d)
        share = weights[locus] / sum(weights.values())
        rows.append(
            {
                "Локус": LOCUS_LABEL[locus],
                "Реципієнт": " | ".join(r) or "—",
                "Донор": " | ".join(d) or "—",
                "Зіставлення": matching,
                "Бали": f"{points} з {MAX_LOCUS_POINTS}",
                "Частка ваги": round(share, 3),
                "Внесок, п.п.": round(share * points / MAX_LOCUS_POINTS * 100, 1),
            }
        )
    return rows


# ================================================================ running algorithms
def solve_pairs(similarity, method, threshold):
    "Run a method -> (pairs [(i, j)], time in seconds)"
    start = time.perf_counter()
    result = SOLVERS[method](similarity, threshold)
    elapsed = time.perf_counter() - start
    if not is_valid(result, similarity, threshold):
        raise RuntimeError(
            "розподіл некоректний: донора призначено двічі або схожість пари нижча за поріг"
        )
    pairs = [(i, int(j)) for i, j in enumerate(result["pairs"]) if j is not None]
    return pairs, elapsed


def total(similarity, pairs):
    "Sum of similarity over the chosen pairs"
    return float(sum(similarity[i, j] for i, j in pairs))


def forced_assignment(similarity, threshold, i, j):
    "The best assignment in which recipient i must get donor j"
    similarity = np.asarray(similarity, dtype=float)
    cost = build_cost(similarity, threshold)
    if not np.isfinite(cost[i, j]):
        raise ValueError("пара нижча за поріг")
    kept = cost[i, j]
    cost[i, :] = np.inf  # recipient i may take only donor j
    cost[i, j] = kept
    col_of_row, _, _, _ = hungarian_algorithm.hungarian(cost)
    return decode(col_of_row, similarity)


@cache_data
def sim_matrix(recipients, donors, weights, check_blood=True):
    "N x M similarity matrix; with check_blood incompatible blood groups give FORBIDDEN (-1)"
    similarity = similarity_matrix(
        recipients, donors, effective_weights(weights), check_blood=check_blood
    )
    return np.round(np.asarray(similarity, dtype=float), 6)


@cache_data
def murty_backups(similarity, k, threshold, n_backups):
    "Backup donors for every recipient (from the k best assignments, Murty)"
    return backups(similarity, k, threshold, n_backups)


@cache_data
def murty_k_best(similarity, k, threshold):
    "k best assignments (Murty)"
    return k_best(similarity, k, threshold)


@cache_data
def methods_benchmark(similarity, threshold):
    "Run every method 3 times: sum of similarity, number of pairs, best time"
    rows = []
    for method, name in METHODS.items():
        runs = [solve_pairs(similarity, method, threshold) for _ in range(3)]
        pairs = runs[-1][0]
        best_time = min(elapsed for _, elapsed in runs)
        s = total(similarity, pairs)
        rows.append(
            {
                "Метод": name,
                "Сума схожості": round(s, 1),
                "Пар": len(pairs),
                "Середня схожість, %": round(s / len(pairs), 1) if pairs else 0.0,
                "Час, мс": round(best_time * 1000, 3),
            }
        )
    return pd.DataFrame(rows)


# ================================================================ tables
def results_table(similarity, recipients, donors, pairs, backups_by_recipient, n_backups):
    "Main result table: one row per pair + backup donors"
    rows = []
    for i, j in pairs:
        r, d = recipients[i], donors[j]
        a, b, dr = (locus_score(hla_of(r).get(locus), hla_of(d).get(locus)) for locus in LOCI)
        row = {
            "Реципієнт": r["id"],
            "Донор": d["id"],
            "Схожість, %": round(float(similarity[i, j]), 1),
            "Збіг A-B-DR (бали з 4)": f"A:{a} B:{b} DR:{dr}",
            "Невідповідності A-B-DR": mismatches(r, d),
            "Кров (реципієнт ← донор)": f"{blood_label(r)} ← {blood_label(d)}",
            "HLA реципієнта (A·B·DR)": short_hla(r),
            "HLA донора (A·B·DR)": short_hla(d),
        }
        reserve = [(k, s) for k, s in backups_by_recipient[i] if k != j][:n_backups]
        for number, (k, s) in enumerate(reserve, 1):
            row[f"Резерв {number}"] = f"{donors[k]['id']} ({s:.0f}%)"
        rows.append(row)
    df = pd.DataFrame(rows)
    return df if df.empty else df.fillna("—")


def blood_table(recipients, donors):
    "Blood groups of recipients and donors + share of donors compatible with each recipient group"
    rows = []
    for blood_type in [*BLOOD, None]:
        n_recipients = sum(p.get("blood_type") == blood_type for p in recipients)
        n_donors = sum(p.get("blood_type") == blood_type for p in donors)
        if blood_type is None and n_recipients == n_donors == 0:
            continue
        n_compatible = sum(
            blood_type is None
            or not d.get("blood_type")
            or blood_type in BLOOD[d["blood_type"]]
            for d in donors
        )
        rows.append(
            {
                "Група": blood_type or "невідома",
                "Реципієнтів": n_recipients,
                "Донорів": n_donors,
                "Сумісних донорів, %": round(100 * n_compatible / len(donors), 1) if donors else 0.0,
            }
        )
    return pd.DataFrame(rows)


# ================================================================ charts
# colours shared with the report figures (matching/report_plots.py)
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
METHOD_COLORS = {"hungarian": "#257de0", "auction": "#f47230", "greedy": "#00b894"}
REPORT_COLORS = {"Hungarian": "#257de0", "Auction": "#f47230", "Greedy": "#00b894", "scipy": "#85008a"}
REPORT_SYMBOLS = {"Hungarian": "circle", "Auction": "square", "Greedy": "triangle-up", "scipy": "diamond"}


def heatmap_figure(similarity, recipient_ids, donor_ids, pairs, show_text):
    "Heatmap of S; pairs forbidden by blood group (-1) are grey cells marked ✗, chosen pairs are framed"
    similarity = np.asarray(similarity, dtype=float)
    forbidden = similarity < 0
    text = None
    if show_text:
        numbers = np.round(np.maximum(similarity, 0)).astype(int).astype(str)
        text = np.where(forbidden, "✗", numbers)
    fig = go.Figure(
        go.Heatmap(
            z=np.where(forbidden, np.nan, similarity),
            x=donor_ids,
            y=recipient_ids,
            colorscale="Viridis",
            zmin=0,
            zmax=100,
            colorbar={"title": "%"},
            hoverongaps=False,
            text=text,
            texttemplate="%{text}" if show_text else None,
            hovertemplate="Реципієнт %{y}<br>Донор %{x}<br>%{z:.1f}%<extra></extra>",
        )
    )
    if forbidden.any():  # invisible markers so that grey cells also have a hover text
        rows, cols = np.where(forbidden)
        fig.add_trace(
            go.Scatter(
                x=[donor_ids[j] for j in cols],
                y=[recipient_ids[i] for i in rows],
                mode="markers",
                marker={"size": 8, "opacity": 0},
                showlegend=False,
                hovertemplate="Реципієнт %{y}<br>Донор %{x}<br>несумісні групи крові<extra></extra>",
            )
        )
    for i, j in pairs:
        fig.add_shape(
            type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5,
            line={"color": "#ff4b4b", "width": 3},
        )
    fig.update_yaxes(type="category", autorange="reversed", title="Реципієнти")
    fig.update_xaxes(type="category", side="top", title="Донори")
    fig.update_layout(
        height=max(420, 24 * len(recipient_ids) + 140),
        margin={"l": 10, "r": 10, "t": 60, "b": 10},
        plot_bgcolor="#cbd5e1",
    )
    return fig


def _report_layout(fig, title, height):
    "White background, light grid, title on the left - like the report figures"
    fig.update_layout(
        title={"text": title, "x": 0.01, "xanchor": "left", "font": {"size": 16, "color": INK}},
        height=height,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": INK_2, "size": 13},
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, linecolor=AXIS, zeroline=False, automargin=True)
    fig.update_yaxes(showgrid=False, linecolor=AXIS, zeroline=False, automargin=True, ticksuffix=" ")
    return fig


def _bar_chart(df, column, title, fmt, log=False):
    "Horizontal bars, one per method, coloured like in the report"
    keys = {name: key for key, name in METHODS.items()}
    fig = go.Figure(
        go.Bar(
            x=df[column],
            y=df["Метод"],
            orientation="h",
            marker_color=[METHOD_COLORS[keys[name]] for name in df["Метод"]],
            width=0.6,
            text=[fmt(value) for value in df[column]],
            textposition="outside",
            cliponaxis=False,
            textfont={"color": INK},
            hovertemplate="%{y}: %{text}<extra></extra>",
        )
    )
    _report_layout(fig, title, 80 + 55 * len(df))
    fig.update_yaxes(autorange="reversed")
    if log:
        positive = df[column][df[column] > 0]
        low = np.log10(positive.min()) if len(positive) else -3
        high = np.log10(positive.max()) if len(positive) else 0
        fig.update_xaxes(
            type="log", title="мс (лог. шкала)", dtick=1,
            range=[np.floor(low) - 0.2, high + 0.25 * max(high - low, 1) + 0.3],
        )
    else:
        top = float(df[column].max())
        fig.update_xaxes(range=[0, top * 1.2 if top > 0 else 1])
    return fig


def comparison_figures(comparison_df):
    "Methods comparison (table from methods_benchmark): loss vs. optimum, number of pairs, time"
    df = comparison_df.copy()
    best = df["Сума схожості"].max()
    df["Втрата, %"] = (100 * (best - df["Сума схожості"]) / best).round(2) if best > 0 else 0.0
    return {
        "loss": _bar_chart(
            df, "Втрата, %", "Наскільки метод гірший за оптимум (сума схожості)", lambda v: f"{v:.2f}%"
        ),
        "pairs": _bar_chart(df, "Пар", "Кількість пар", lambda v: f"{int(v)}"),
        "time": _bar_chart(df, "Час, мс", "Час виконання", lambda v: f"{v:g} мс", log=True),
    }


def blood_figure(blood_df):
    "Recipients and donors per blood group"
    fig = go.Figure()
    for column, color in (("Реципієнтів", "#257de0"), ("Донорів", "#f47230")):
        fig.add_trace(
            go.Bar(
                x=blood_df["Група"],
                y=blood_df[column],
                name=column,
                marker_color=color,
                text=blood_df[column],
                textposition="outside",
                cliponaxis=False,
                textfont={"color": INK},
            )
        )
    _report_layout(fig, "Групи крові", 380)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, title="кількість")
    fig.update_layout(
        barmode="group",
        showlegend=True,
        legend={"orientation": "h", "x": 1, "xanchor": "right", "y": 1.08, "font": {"color": INK_2}},
    )
    return fig


def report_time_figure():
    "time.png from the report as an interactive chart (report/figures/time.csv), or None"
    path = REPORT_FOLDER / "time.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    fig = go.Figure()
    for solver, group in df.groupby("solver", sort=False):
        group = group.sort_values("n")
        fig.add_trace(
            go.Scatter(
                x=group["n"],
                y=group["time"] * 1000,
                name=solver,
                mode="lines+markers",
                line={"color": REPORT_COLORS.get(solver), "width": 2.5},
                marker={"symbol": REPORT_SYMBOLS.get(solver, "circle"), "size": 9},
                customdata=group["m"],
                hovertemplate=f"{solver}<br>n = %{{x}}, m = %{{customdata}}<br>%{{y:.3g}} мс<extra></extra>",
            )
        )
    _report_layout(fig, "Час роботи алгоритмів призначення (бенчмарк зі звіту)", 440)
    sizes = sorted(df["n"].unique())
    fig.update_xaxes(
        type="log", tickvals=sizes, ticktext=[str(size) for size in sizes],
        title="n - кількість реципієнтів (донорів m = 1.5*n)",
    )
    fig.update_yaxes(type="log", showgrid=True, gridcolor=GRID, dtick=1, title="час, мс (лог. шкала)")
    fig.update_layout(
        showlegend=True,
        legend={"x": 0.01, "y": 0.99, "bgcolor": "rgba(0,0,0,0)", "font": {"color": INK_2}},
    )
    return fig


# ================================================================ explanations
def blood_context(recipients, donors, similarity, hla_similarity):
    """Data for blood-aware explanations. hla_similarity is the matrix WITHOUT the blood check
    (`similarity` is not used, kept for compatibility)."""
    return {
        "recipients": recipients,
        "donors": donors,
        "hla_similarity": np.asarray(hla_similarity, dtype=float),
    }


def best_by_hla(i, similarity, blood):
    "Best donor for recipient i ignoring blood: (j, HLA score, blocked by blood?)"
    hla_row = blood["hla_similarity"][i]
    j = int(np.argmax(hla_row))
    return j, float(hla_row[j]), bool(similarity[i, j] < 0)


def _candidates(similarity, i, threshold):
    "Donors that pass the threshold for recipient i, best first"
    row = similarity[i]
    return [int(j) for j in np.argsort(-row, kind="stable") if row[j] >= threshold]


def _owners(pairs):
    "{j: i} - which recipient got donor j"
    return {j: i for i, j in pairs}


def _verdict(difference):
    if difference < -TOLERANCE:
        return "сума схожості впала б"
    if difference > TOLERANCE:
        return "сума зросла б, тобто поточний метод тут не оптимальний"
    return "сума не змінилась (рівноцінні розподіли)"


def _blood_note(i, similarity, threshold, blood, donor_ids):
    "Sentence about donors that pass the threshold by HLA but are blocked by blood (or '')"
    row, hla_row = similarity[i], blood["hla_similarity"][i]
    blocked = np.where((row < 0) & (hla_row >= threshold))[0]
    if blocked.size == 0:
        return ""
    j = int(blocked[np.argmax(hla_row[blocked])])
    recipient = blood["recipients"][i]
    needed = ", ".join(donor_types_for(recipient.get("blood_type")))
    return (
        f" Ще {blocked.size} донор(ів) проходять поріг за HLA, але несумісні за групою крові "
        f"(найкращий {donor_ids[j]}: {hla_row[j]:.1f}%, група {blood_label(blood['donors'][j])}; "
        f"реципієнту групи {blood_label(recipient)} підходять донори груп {needed})."
    )


def _no_blood_match_text(i, similarity, threshold, donor_ids, blood):
    "Text for a recipient whose every pair is FORBIDDEN by blood group"
    n_donors = similarity.shape[1]
    if not blood:
        return f"Жоден з {n_donors} донорів не має сумісної групи крові (усі пари мають {FORBIDDEN})."
    recipient = blood["recipients"][i]
    needed = ", ".join(donor_types_for(recipient.get("blood_type")))
    counts = Counter(blood_label(d) for d in blood["donors"])
    present = ", ".join(f"{t}: {c}" for t, c in sorted(counts.items()))
    j, hla_score, _ = best_by_hla(i, similarity, blood)
    ending = ", що проходить поріг." if hla_score >= threshold else ", але й він нижче порогу."
    return (
        f"Група крові реципієнта {blood_label(recipient)} сумісна лише з донорами груп {needed}, "
        f"але серед {n_donors} донорів таких немає (є: {present}); усі пари мають {FORBIDDEN}."
        f" Без перевірки крові найкращим був би {donor_ids[j]} "
        f"({hla_score:.1f}%, група {blood_label(blood['donors'][j])}){ending}"
    )


def unmatched_reason(i, similarity, threshold, owner, recipient_ids, donor_ids, blood=None):
    """
    Why recipient i has no donor. Returns dict(kind, best, short), kind is one of:
      no_donors    - there are no donors at all;
      blood        - every pair is FORBIDDEN: no donor with a compatible blood group;
      threshold    - no compatible donor reaches the threshold;
      taken        - donors above the threshold exist, but all of them went to other recipients;
      inconsistent - a free donor above the threshold exists, but the method did not assign them.
    owner = {j: i} for the current pairs.
    """
    n_recipients, n_donors = similarity.shape
    if n_donors == 0:
        return dict(kind="no_donors", best=None, short="Немає жодного донора.")
    row = similarity[i]
    if (row < 0).all():
        text = _no_blood_match_text(i, similarity, threshold, donor_ids, blood)
        return dict(kind="blood", best=None, short=text)

    note = _blood_note(i, similarity, threshold, blood, donor_ids) if blood else ""
    candidates = _candidates(similarity, i, threshold)
    if not candidates:
        best = int(np.argmax(row))
        text = (
            f"Жоден сумісний донор не досягає порогу {threshold}%: найкращий {donor_ids[best]} має "
            f"{row[best]:.1f}%, бракує {threshold - row[best]:.1f} п.п."
        )
        return dict(kind="threshold", best=best, short=text + note)

    free = [j for j in candidates if j not in owner]
    if free:
        j = free[0]
        text = (
            f"Донор {donor_ids[j]} ({row[j]:.1f}%) вільний і проходить поріг, але "
            "метод його не призначив: це неточність алгоритму, перевірте результат."
        )
        return dict(kind="inconsistent", best=j, short=text)

    shown = ", ".join(
        f"{donor_ids[j]} ({row[j]:.1f}%) → {recipient_ids[owner[j]]} ({similarity[owner[j], j]:.1f}%)"
        for j in candidates[:3]
    )
    more = f" і ще {len(candidates) - 3}" if len(candidates) > 3 else ""
    shortage = ""
    if n_recipients > n_donors:
        shortage = (
            f" Донорів ({n_donors}) менше, ніж реципієнтів ({n_recipients}): щонайменше "
            f"{n_recipients - n_donors} реципієнтів неминуче лишаються без донора."
        )
    text = (
        f"Донорів, що проходять поріг: {len(candidates)}, але всі вже віддані іншим парам: "
        f"{shown}{more}.{shortage}"
    )
    return dict(kind="taken", best=candidates[0], short=text + note)


def unmatched_details(i, similarity, threshold, pairs, method, recipient_ids, donor_ids, blood=None):
    "Lines of text explaining why recipient i got no donor and what would change"
    owner = _owners(pairs)
    reason = unmatched_reason(i, similarity, threshold, owner, recipient_ids, donor_ids, blood)
    lines = [f"**{recipient_ids[i]}.** {reason['short']}"]

    if reason["kind"] == "blood":
        lines.append(
            "Що можна зробити: додати донора з підходящою групою крові або вимкнути "
            "перевірку групи крові в бічній панелі (лише для аналізу: у реальному "
            "підборі несумісна кров неприпустима)."
        )
    elif reason["kind"] == "threshold":
        best = reason["best"]
        lines.append(
            f"Якщо знизити поріг до {similarity[i, best]:.1f}% або нижче, реципієнт зможе "
            f"претендувати на донора {donor_ids[best]}."
        )
    if reason["kind"] != "taken":
        return lines

    current_total, current_n = total(similarity, pairs), len(pairs)
    lines.append(
        "Що було б, якби реципієнт отримав одного з цих донорів (найкращий розподіл за цієї умови):"
    )
    for j in _candidates(similarity, i, threshold)[:3]:
        holder = owner[j]
        try:
            forced = forced_assignment(similarity, threshold, i, j)
        except Exception:
            continue
        difference = forced["total"] - current_total
        lines.append(
            f"- {donor_ids[j]} ({similarity[i, j]:.1f}%) зараз у {recipient_ids[holder]} "
            f"({similarity[holder, j]:.1f}%). Якщо віддати його {recipient_ids[i]}: сума "
            f"{forced['total']:.1f} замість {current_total:.1f} ({difference:+.1f}), пар "
            f"{forced['n_matched']} замість {current_n}; {_verdict(difference)}."
        )
    if method == "greedy":
        lines.append(
            "Жадібний алгоритм не оптимізує суму: він бере пари за спаданням "
            "схожості, і найкращі для цього реципієнта донори вже були зайняті "
            "парами з не меншою схожістю."
        )
    if method != "hungarian":
        optimal_pairs, _ = solve_pairs(similarity, "hungarian", threshold)
        optimal = dict(optimal_pairs)
        if i in optimal:
            j = optimal[i]
            lines.append(
                f"Угорський алгоритм віддав би {recipient_ids[i]} донора {donor_ids[j]} "
                f"({similarity[i, j]:.1f}%): сума {total(similarity, optimal_pairs):.1f} "
                f"проти {current_total:.1f}."
            )
    return lines


def explain_pair(i, j, similarity, threshold, pairs, method, recipient_ids, donor_ids, blood=None):
    "Explain the pair (recipient i, donor j). Returns (level, text), level: success / info / warning"
    donor_of = dict(pairs)
    owner = _owners(pairs)
    pair_name = f"Пара {recipient_ids[i]} ← {donor_ids[j]} неможлива"

    if similarity[i, j] < 0:
        if not blood:
            return "warning", f"{pair_name}: несумісні групи крові (схожість {FORBIDDEN})."
        return "warning", (
            f"{pair_name}: донор групи {blood_label(blood['donors'][j])} не підходить "
            f"реципієнту групи {blood_label(blood['recipients'][i])} (схожість {FORBIDDEN}). "
            f"HLA-схожість без урахування крові була б {blood['hla_similarity'][i, j]:.1f}%."
        )
    if i not in donor_of:
        reason = unmatched_reason(i, similarity, threshold, owner, recipient_ids, donor_ids, blood)
        return "warning", reason["short"]
    if j != donor_of[i]:
        chosen = donor_of[i]
        return "info", (
            f"Для {recipient_ids[i]} обрано {donor_ids[chosen]} ({similarity[i, chosen]:.1f}%); "
            "зараз ви дивитеся іншу пару для порівняння."
        )

    row = similarity[i]
    best = int(np.argmax(row))
    if row[best] - row[j] < TOLERANCE:
        return "success", "Це найкращий донор для цього реципієнта, і він дістався саме йому."
    holder = owner.get(best)
    if holder is None:
        return "warning", (
            f"Кращий донор {donor_ids[best]} ({row[best]:.1f}%) вільний, але не "
            "обраний: метод працює неточно, перевірте результат."
        )
    head = (
        f"Для {recipient_ids[i]} найкращий донор {donor_ids[best]} ({row[best]:.1f}%), "
        f"але його отримує {recipient_ids[holder]} ({similarity[holder, best]:.1f}%), а "
        f"{recipient_ids[i]} дістається {donor_ids[j]} ({row[j]:.1f}%). "
    )
    if method == "greedy":
        return "info", head + (
            "Жадібний алгоритм бере пари за спаданням схожості, тому пара з вищою схожістю забрала донора раніше."
        )
    current_total = total(similarity, pairs)
    forced = forced_assignment(similarity, threshold, i, best)
    difference = forced["total"] - current_total
    if difference > TOLERANCE:
        return "warning", head + (
            f"Розподіл, де {recipient_ids[i]} отримує {donor_ids[best]}, дає "
            f"більшу суму ({forced['total']:.1f}), тож метод «{METHODS[method]}» тут не оптимальний."
        )
    return "info", head + (
        f"Метод «{METHODS[method]}» максимізує суму схожості всіх пар: "
        f"якщо віддати {donor_ids[best]} цьому реципієнту, найкраща сума "
        f"стане {forced['total']:.1f} замість {current_total:.1f} ({difference:+.1f})."
    )
