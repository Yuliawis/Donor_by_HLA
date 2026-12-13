"""
The layer between the interface and the team modules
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
except ImportError:  # the terminal CLI (cli.py) works without streamlit: caching becomes a no-op

    class _NoStreamlit:
        @staticmethod
        def _no_cache(*args, **kwargs):
            if args and callable(args[0]):
                return args[0]
            return lambda func: func

        cache_data = cache_resource = _no_cache

    st = _NoStreamlit()

from data_prep.generator import PRESETS, generate_people, load_frequencies, make_person
from data_prep.person import Person, PersonError
from matching import auction_algorithm as auction_mod
from matching import greedy as greedy_mod
from matching import hungarian_algorithm as hung_mod
from matching.common import build_cost, decode, is_valid
from matching.murty_algorithm import backups, k_best
from scoring.config import BLOOD, FORBIDDEN, FULL_MATCH, GROUP_MATCH, NO_MATCH, WEIGHTS
from scoring.similarity import (
    allele_score,
    hla_of,
    locus_score,
    mismatches,
    similarity_matrix,
)

LOCI = ["A", "B", "DRB1"]
LOCUS_LABEL = {"A": "A", "B": "B", "DRB1": "DR"}
MAX_LOCUS_POINTS = 2 * FULL_MATCH
METHODS = {"hungarian": "Угорський", "auction": "Аукціонний", "greedy": "Жадібний"}
_SOLVERS = {
    "hungarian": hung_mod.solve,
    "auction": auction_mod.solve,
    "greedy": greedy_mod.solve,
}
TOLERANCE = 1e-9
DATASETS_FOLDER = Path(__file__).parent / "data_prep" / "datasets"


def available_presets():
    "Ready datasets that exist on disk: {name: (n_recipients, n_donors, seed)}"
    return {
        preset_name: preset_config
        for preset_name, preset_config in PRESETS.items()
        if (DATASETS_FOLDER / f"{preset_name}.json").exists()
    }


def split_people(people):
    "Person objects -> (recipients, donors) as dicts, split by the first letter of id (R / D)"
    recipients = [person.to_dict() for person in people if person.id.startswith("R")]
    donors = [person.to_dict() for person in people if person.id.startswith("D")]
    if len(recipients) + len(donors) != len(people):
        raise ValueError(
            "id кожної людини має починатися з R (реципієнт) або D (донор)"
        )
    if not recipients or not donors:
        raise ValueError("потрібен хоча б один реципієнт і один донор")
    return recipients, donors


def people_from_bytes(raw):
    "Content of an uploaded JSON file -> (recipients, donors). Raises ValueError with a clear message."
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


@st.cache_data(show_spinner=False)
def preset_data(preset_name):
    "Ready dataset from data_prep/datasets -> (recipients, donors)"
    with open(DATASETS_FOLDER / f"{preset_name}.json", "rb") as file:
        return people_from_bytes(file.read())


@st.cache_resource(show_spinner=False)
def frequencies():
    "AFND frequency tables (data_prep/frequencies). Raises FrequencyError if files are wrong."
    return load_frequencies()


@st.cache_data(show_spinner=False)
def generate_data(n_recipients, n_donors, seed, missing_rate=0.0):
    "Synthetic recipients and donors from data_prep.generator"
    return split_people(
        generate_people(n_recipients, n_donors, seed, frequencies(), missing_rate)
    )


def new_donor(donor_number, seed, missing_rate=0.0):
    "One new random donor NEW<k> for the scenarios tab"
    return make_person(
        random.Random(seed), f"NEW{donor_number}", frequencies(), missing_rate
    ).to_dict()


def people_to_json(people):
    "List of person dicts -> JSON bytes (same format as data_prep.person.save_people)"
    lines = ["  " + json.dumps(person, ensure_ascii=False) for person in people]
    return ("[\n" + ",\n".join(lines) + "\n]\n").encode("utf-8")


def effective_weights(weights):
    "If all weights are zero scoring would divide by zero: fall back to scoring.config.WEIGHTS"
    locus_weights = {locus: float(weights.get(locus, 0.0)) for locus in LOCI}
    return locus_weights if sum(locus_weights.values()) > 0 else dict(WEIGHTS)


# ---------------------------------------------------------------- display helpers
def _locus_cell(person, locus):
    pair = hla_of(person).get(locus) or []
    return "—" if not pair else "/".join(allele.split("*")[-1] for allele in pair)


def short_hla(person):
    "A-B-DR in a compact form: 02:01/24:02 · 07:02/44:03 · 15:01/04:01 (— = locus is missing)"
    return " · ".join(_locus_cell(person, locus) for locus in LOCI)


def mismatch_str(recipient, donor):
    "Mismatches 'A-B-DR' (scoring.similarity.mismatches)"
    return mismatches(recipient, donor)


def blood_label(person):
    return person.get("blood_type") or "?"


def donor_types_for(recipient_type):
    "Donor blood groups that fit a recipient group (all of them if the group is unknown)"
    if not recipient_type:
        return list(BLOOD)
    return [
        donor_type
        for donor_type, recipients in BLOOD.items()
        if recipient_type in recipients
    ]


_MARK = {
    FULL_MATCH: f"✓✓ {FULL_MATCH}",
    GROUP_MATCH: f"✓ {GROUP_MATCH} (група)",
    NO_MATCH: f"✗ {NO_MATCH}",
}


def _as_allele_pair(alleles):
    alleles = list(alleles or [])
    return alleles * 2 if len(alleles) == 1 else alleles


def breakdown(recipient, donor, weights):
    "Per-locus and per-allele breakdown of a pair similarity (HLA part only, blood is shown separately)"
    locus_weights = effective_weights(weights)
    total_weight = sum(locus_weights.values())
    rows = []
    for locus in LOCI:
        recipient_alleles, donor_alleles = _as_allele_pair(
            hla_of(recipient).get(locus)
        ), _as_allele_pair(hla_of(donor).get(locus))
        share = locus_weights[locus] / total_weight
        if len(recipient_alleles) == 2 and len(donor_alleles) == 2:
            straight = allele_score(
                recipient_alleles[0], donor_alleles[0]
            ) + allele_score(recipient_alleles[1], donor_alleles[1])
            crossed = allele_score(
                recipient_alleles[0], donor_alleles[1]
            ) + allele_score(recipient_alleles[1], donor_alleles[0])
            pairing = [(0, 0), (1, 1)] if straight >= crossed else [(0, 1), (1, 0)]
            parts = [
                f"{recipient_alleles[recipient_allele_index]} ↔ {donor_alleles[donor_allele_index]}: {_MARK[allele_score(recipient_alleles[recipient_allele_index], donor_alleles[donor_allele_index])]}"
                for recipient_allele_index, donor_allele_index in pairing
            ]
            matching = "   ".join(parts)
        else:
            matching = "локус не типізовано: 0 балів"
        points = locus_score(recipient_alleles, donor_alleles)
        rows.append(
            {
                "Локус": LOCUS_LABEL[locus],
                "Реципієнт": (
                    " | ".join(recipient_alleles) if recipient_alleles else "—"
                ),
                "Донор": " | ".join(donor_alleles) if donor_alleles else "—",
                "Зіставлення": matching,
                "Бали": f"{points} з {MAX_LOCUS_POINTS}",
                "Частка ваги": round(share, 3),
                "Внесок, п.п.": round(share * points / MAX_LOCUS_POINTS * 100, 1),
            }
        )
    return rows


# ---------------------------------------------------------------- running algorithms
def solve_pairs(similarity, method, threshold):
    "Returns (pairs [(i, j)], time in seconds)"
    start_time = time.perf_counter()
    result = _SOLVERS[method](similarity, threshold)
    elapsed = time.perf_counter() - start_time
    if not is_valid(result, similarity, threshold):
        raise RuntimeError(
            "розподіл некоректний: донора призначено двічі або схожість пари нижча за поріг"
        )
    pairs = [
        (recipient_index, int(donor_index))
        for recipient_index, donor_index in enumerate(result["pairs"])
        if donor_index is not None
    ]
    return pairs, elapsed


def total(similarity, pairs):
    return float(
        sum(
            similarity[recipient_index, donor_index]
            for recipient_index, donor_index in pairs
        )
    )


def locus_points(recipient, donor):
    "Scores (0–4) for loci A, B and DRB1"
    return [
        locus_score(hla_of(recipient).get(locus), hla_of(donor).get(locus))
        for locus in LOCI
    ]


# ---------------------------------------------------------------- sreamlit cached wrappers
@st.cache_data(show_spinner=False)
def sim_matrix(recipients, donors, weights, check_blood=True):
    "N × M similarity matrix; with check_blood incompatible blood groups give FORBIDDEN (-1)"
    similarity = similarity_matrix(
        recipients, donors, effective_weights(weights), check_blood=check_blood
    )
    return np.round(np.asarray(similarity, dtype=float), 6)


@st.cache_data(show_spinner=False)
def murty_backups(similarity, k_distributions, threshold, n_backups):
    "Backup donors fot Murty algorithm"
    return backups(similarity, k_distributions, threshold, n_backups)


@st.cache_data(show_spinner=False)
def murty_k_best(similarity, k_distributions, threshold):
    "k best distributions"
    return k_best(similarity, k_distributions, threshold)


@st.cache_data(show_spinner=False)
def methods_benchmark(similarity, threshold):
    "Various algorithms performance benchmark"
    rows = []
    for method_key, method_name in METHODS.items():
        best_time, found_pairs = 1e9, []
        for _ in range(3):
            found_pairs, elapsed = solve_pairs(similarity, method_key, threshold)
            best_time = min(best_time, elapsed)
        total_similarity = total(similarity, found_pairs)
        rows.append(
            {
                "Метод": method_name,
                "Сума схожості": round(total_similarity, 1),
                "Пар": len(found_pairs),
                "Середня схожість, %": (
                    round(total_similarity / len(found_pairs), 1)
                    if found_pairs
                    else 0.0
                ),
                "Час, мс": round(best_time * 1000, 3),
            }
        )
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- tables and graphs
def results_table(
    similarity, recipients, donors, pairs, backups_by_recipient, n_backups
):
    "Main tab resulting table"
    rows = []
    for recipient_index, donor_index in pairs:
        points_a, points_b, points_drb1 = locus_points(
            recipients[recipient_index], donors[donor_index]
        )
        row = {
            "Реципієнт": recipients[recipient_index]["id"],
            "Донор": donors[donor_index]["id"],
            "Схожість, %": round(float(similarity[recipient_index, donor_index]), 1),
            "Збіг A-B-DR (бали з 4)": f"A:{points_a} B:{points_b} DR:{points_drb1}",
            "Невідповідності A-B-DR": mismatch_str(
                recipients[recipient_index], donors[donor_index]
            ),
            "Кров (реципієнт ← донор)": f"{blood_label(recipients[recipient_index])} ← {blood_label(donors[donor_index])}",
            "HLA реципієнта (A·B·DR)": short_hla(recipients[recipient_index]),
            "HLA донора (A·B·DR)": short_hla(donors[donor_index]),
        }
        reserve = [
            (reserve_donor_index, reserve_similarity)
            for reserve_donor_index, reserve_similarity in backups_by_recipient[
                recipient_index
            ]
            if reserve_donor_index != donor_index
        ][:n_backups]
        for reserve_number, (reserve_donor_index, reserve_similarity) in enumerate(
            reserve, 1
        ):
            row[f"Резерв {reserve_number}"] = (
                f"{donors[reserve_donor_index]['id']} ({reserve_similarity:.0f}%)"
            )
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.fillna("—") if not df.empty else df


def heatmap_figure(similarity, recipient_ids, donor_ids, pairs, show_text):
    "Heatmap for given sim matrix; pairs forbidden by blood group (-1) are grey cells marked ✗"
    similarity = np.asarray(similarity, dtype=float)
    forbidden = similarity < 0
    heat_values = np.where(forbidden, np.nan, similarity)
    cell_text = None
    if show_text:
        cell_text = np.where(
            forbidden,
            "✗",
            np.round(np.where(forbidden, 0, similarity)).astype(int).astype(str),
        )
    fig = go.Figure(
        go.Heatmap(
            z=heat_values,
            x=donor_ids,
            y=recipient_ids,
            colorscale="Viridis",
            zmin=0,
            zmax=100,
            colorbar={"title": "%"},
            hoverongaps=False,
            text=cell_text,
            texttemplate="%{text}" if show_text else None,
            hovertemplate="Реципієнт %{y}<br>Донор %{x}<br>%{z:.1f}%<extra></extra>",
        )
    )
    if forbidden.any():  # hover for grey cells
        forbidden_rows, forbidden_cols = np.where(forbidden)
        fig.add_trace(
            go.Scatter(
                x=[donor_ids[donor_index] for donor_index in forbidden_cols],
                y=[
                    recipient_ids[recipient_index] for recipient_index in forbidden_rows
                ],
                mode="markers",
                marker={"size": 8, "opacity": 0},
                showlegend=False,
                hovertemplate="Реципієнт %{y}<br>Донор %{x}<br>несумісні групи крові<extra></extra>",
            )
        )
    for recipient_index, donor_index in pairs:
        fig.add_shape(
            type="rect",
            x0=donor_index - 0.5,
            x1=donor_index + 0.5,
            y0=recipient_index - 0.5,
            y1=recipient_index + 0.5,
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


def step_figure(step, recipient_labels, donor_labels):
    "Hunagrian demostration step"
    matrix = np.array(step["M"])
    if step["zeros"]:
        heat_values, colorscale, value_min, value_max = (
            (matrix == 0).astype(int),
            [[0, "#eef1f5"], [1, "#9be3b0"]],
            0,
            1,
        )
    else:
        heat_values, colorscale, value_min, value_max = (
            matrix,
            [[0, "#f1f5f9"], [1, "#93c5fd"]],
            0,
            max(int(matrix.max()), 1),
        )
    size = len(matrix)
    fig = go.Figure(
        go.Heatmap(
            z=heat_values,
            x=donor_labels,
            y=recipient_labels,
            text=matrix,
            texttemplate="%{text}",
            textfont=dict(size=22, color="#111"),
            colorscale=colorscale,
            zmin=value_min,
            zmax=value_max,
            showscale=False,
            hoverinfo="skip",
            xgap=3,
            ygap=3,
        )
    )
    for covered_row in step["rows"]:
        fig.add_shape(
            type="line",
            x0=-0.5,
            x1=size - 0.5,
            y0=covered_row,
            y1=covered_row,
            line={"color": "#e11d48", "width": 6},
        )
    for covered_col in step["cols"]:
        fig.add_shape(
            type="line",
            x0=covered_col,
            x1=covered_col,
            y0=-0.5,
            y1=size - 0.5,
            line={"color": "#e11d48", "width": 6},
        )
    for recipient_index, donor_index in step["assign"]:
        fig.add_shape(
            type="rect",
            x0=donor_index - 0.5,
            x1=donor_index + 0.5,
            y0=recipient_index - 0.5,
            y1=recipient_index + 0.5,
            line={"color": "#15803d", "width": 5},
        )
    fig.update_yaxes(type="category", autorange="reversed")
    fig.update_xaxes(type="category", side="top")
    fig.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": "#111", "size": 14},
    )
    return fig


def forced_assignment(similarity, threshold, recipient_index, donor_index):
    "The best allocation, provided that recipient i must receive donor j."
    similarity = np.asarray(similarity, dtype=float)
    cost_matrix = build_cost(similarity, threshold)
    if not np.isfinite(cost_matrix[recipient_index, donor_index]):
        raise ValueError("пара нижча за поріг")
    kept_cost = cost_matrix[recipient_index, donor_index]
    cost_matrix[recipient_index, :] = np.inf
    cost_matrix[recipient_index, donor_index] = kept_cost
    col_of_row, _, _, _ = hung_mod.hungarian(cost_matrix)
    return decode(col_of_row, similarity)


def _candidates(similarity, recipient_index, threshold):
    "Donors who meet the threshold for recipient i"
    row = similarity[recipient_index]
    return [
        int(donor_index)
        for donor_index in np.argsort(-row, kind="stable")
        if row[donor_index] >= threshold
    ]


def _verdict(difference):
    if difference < -TOLERANCE:
        return "сума схожості впала б"
    if difference > TOLERANCE:
        return "сума зросла б, тобто поточний метод тут не оптимальний"
    return "сума не змінилась (рівноцінні розподіли)"


def blood_context(recipients, donors, similarity, hla_similarity):
    """Data for blood-aware explanations. hla_similarity is the matrix WITHOUT blood check
    (the same matrix as S when the check is off or nothing was forbidden)."""
    return {
        "recipients": recipients,
        "donors": donors,
        "hla_similarity": np.asarray(hla_similarity, dtype=float),
    }


def best_by_hla(recipient_index, similarity, blood):
    "Best donor for recipient i ignoring blood: (j, hla score, blocked by blood?)"
    donor_index = int(np.argmax(blood["hla_similarity"][recipient_index]))
    return (
        donor_index,
        float(blood["hla_similarity"][recipient_index, donor_index]),
        bool(similarity[recipient_index, donor_index] < 0),
    )


def _blood_note(recipient_index, similarity, threshold, blood, donor_ids):
    "Sentence about donors that pass the threshold by HLA but are blocked by blood (or '')"
    row, hla_row = similarity[recipient_index], blood["hla_similarity"][recipient_index]
    blocked = np.where((row < 0) & (hla_row >= threshold))[0]
    if blocked.size == 0:
        return ""
    best_blocked_index = int(blocked[np.argmax(hla_row[blocked])])
    needed_types = ", ".join(
        donor_types_for(blood["recipients"][recipient_index].get("blood_type"))
    )
    return (
        f" Ще {blocked.size} донор(ів) проходять поріг за HLA, але несумісні за групою крові "
        f"(найкращий {donor_ids[best_blocked_index]}: {hla_row[best_blocked_index]:.1f}%, група {blood_label(blood['donors'][best_blocked_index])}; "
        f"реципієнту групи {blood_label(blood['recipients'][recipient_index])} підходять донори груп {needed_types})."
    )


def unmatched_reason(
    recipient_index,
    similarity,
    threshold,
    recipient_of_donor,
    recipient_ids,
    donor_ids,
    blood=None,
):
    """
    Reason for a recipient with no donor.
    Returns dict(kind, short, best):
      no_donors    – there are no donors at all;
      blood        – every pair is forbidden (-1): no donor with a compatible blood group;
      threshold    – no compatible donor meets the threshold;
      taken        – there are donors above the threshold, but they have all been allocated to other pairs;
      inconsistent – a free donor above the threshold exists, but the method has not assigned them
    `blood` (see blood_context) adds details about blood groups to the text.
    """
    n_recipients, n_donors = similarity.shape
    if n_donors == 0:
        return dict(kind="no_donors", best=None, short="Немає жодного донора.")
    row = similarity[recipient_index]
    if (row < 0).all():
        recipient_type = (
            blood_label(blood["recipients"][recipient_index]) if blood else "?"
        )
        text = f"Жоден з {n_donors} донорів не має сумісної групи крові (усі пари мають {FORBIDDEN})."
        if blood:
            needed_types = ", ".join(
                donor_types_for(blood["recipients"][recipient_index].get("blood_type"))
            )
            donor_type_counts = ", ".join(
                f"{blood_type}: {count}"
                for blood_type, count in sorted(
                    Counter(blood_label(donor) for donor in blood["donors"]).items()
                )
            )
            text = (
                f"Група крові реципієнта {recipient_type} сумісна лише з донорами груп {needed_types}, "
                f"але серед {n_donors} донорів таких немає (є: {donor_type_counts}); усі пари мають {FORBIDDEN}."
            )
            donor_index, hla_score, _ = best_by_hla(recipient_index, similarity, blood)
            text += (
                f" Без перевірки крові найкращим був би {donor_ids[donor_index]} "
                f"({hla_score:.1f}%, група {blood_label(blood['donors'][donor_index])})"
                + (
                    ", що проходить поріг."
                    if hla_score >= threshold
                    else ", але й він нижче порогу."
                )
            )
        return dict(kind="blood", best=None, short=text)
    order = np.argsort(-row, kind="stable")
    best_index = int(order[0])
    note = (
        _blood_note(recipient_index, similarity, threshold, blood, donor_ids)
        if blood
        else ""
    )
    candidates = _candidates(similarity, recipient_index, threshold)
    if not candidates:
        return dict(
            kind="threshold",
            best=best_index,
            short=(
                f"Жоден сумісний донор не досягає порогу {threshold}%: найкращий {donor_ids[best_index]} має "
                f"{row[best_index]:.1f}%, бракує {threshold - row[best_index]:.1f} п.п."
                + note
            ),
        )
    free_donors = [
        donor_index
        for donor_index in candidates
        if donor_index not in recipient_of_donor
    ]
    if free_donors:
        donor_index = free_donors[0]
        return dict(
            kind="inconsistent",
            best=donor_index,
            short=(
                f"Донор {donor_ids[donor_index]} ({row[donor_index]:.1f}%) вільний і проходить поріг, але "
                "метод його не призначив: це неточність алгоритму, перевірте результат."
            ),
        )
    shown = ", ".join(
        f"{donor_ids[donor_index]} ({row[donor_index]:.1f}%) → {recipient_ids[recipient_of_donor[donor_index]]} ({similarity[recipient_of_donor[donor_index], donor_index]:.1f}%)"
        for donor_index in candidates[:3]
    )
    more_text = f" і ще {len(candidates) - 3}" if len(candidates) > 3 else ""
    shortage = (
        f" Донорів ({n_donors}) менше, ніж реципієнтів ({n_recipients}): щонайменше {n_recipients - n_donors} "
        "реципієнтів неминуче лишаються без донора."
        if n_recipients > n_donors
        else ""
    )
    return dict(
        kind="taken",
        best=candidates[0],
        short=(
            f"Донорів, що проходять поріг: {len(candidates)}, але всі вже віддані іншим парам: "
            f"{shown}{more_text}.{shortage}" + note
        ),
    )


def unmatched_details(
    recipient_index,
    similarity,
    threshold,
    pairs,
    method,
    recipient_ids,
    donor_ids,
    blood=None,
):
    "An explanation for lack of donor for picked recipient"
    recipient_of_donor = {
        pair_donor: pair_recipient for pair_recipient, pair_donor in pairs
    }
    reason = unmatched_reason(
        recipient_index,
        similarity,
        threshold,
        recipient_of_donor,
        recipient_ids,
        donor_ids,
        blood,
    )
    lines = [f"**{recipient_ids[recipient_index]}.** {reason['short']}"]
    if reason["kind"] == "blood":
        lines.append(
            "Що можна зробити: додати донора з підходящою групою крові або вимкнути "
            "перевірку групи крові в бічній панелі (лише для аналізу: у реальному "
            "підборі несумісна кров неприпустима)."
        )
        return lines
    if reason["kind"] == "threshold":
        best_index = reason["best"]
        lines.append(
            f"Якщо знизити поріг до {similarity[recipient_index, best_index]:.1f}% або нижче, реципієнт зможе "
            f"претендувати на донора {donor_ids[best_index]}."
        )
        return lines
    if reason["kind"] != "taken":
        return lines

    cur_total, cur_n = total(similarity, pairs), len(pairs)
    lines.append(
        "Що було б, якби реципієнт отримав одного з цих донорів (найкращий розподіл за цієї умови):"
    )
    for donor_index in _candidates(similarity, recipient_index, threshold)[:3]:
        holder_index = recipient_of_donor[donor_index]
        try:
            forced = forced_assignment(
                similarity, threshold, recipient_index, donor_index
            )
        except Exception:
            continue
        difference = forced["total"] - cur_total
        lines.append(
            f"- {donor_ids[donor_index]} ({similarity[recipient_index, donor_index]:.1f}%) зараз у {recipient_ids[holder_index]} ({similarity[holder_index, donor_index]:.1f}%). "
            f"Якщо віддати його {recipient_ids[recipient_index]}: сума {forced['total']:.1f} замість "
            f"{cur_total:.1f} ({difference:+.1f}), пар {forced['n_matched']} замість {cur_n}; "
            f"{_verdict(difference)}."
        )
    if method == "greedy":
        lines.append(
            "Жадібний алгоритм не оптимізує суму: він бере пари за спаданням "
            "схожості, і найкращі для цього реципієнта донори вже були зайняті "
            "парами з не меншою схожістю."
        )
    if method != "hungarian":
        optimal_pairs, _ = solve_pairs(similarity, "hungarian", threshold)
        if recipient_index in dict(optimal_pairs):
            donor_index = dict(optimal_pairs)[recipient_index]
            lines.append(
                f"Угорський алгоритм віддав би {recipient_ids[recipient_index]} донора {donor_ids[donor_index]} "
                f"({similarity[recipient_index, donor_index]:.1f}%): сума {total(similarity, optimal_pairs):.1f} проти {cur_total:.1f}."
            )
    return lines


def explain_pair(
    recipient_index,
    donor_index,
    similarity,
    threshold,
    pairs,
    method,
    recipient_ids,
    donor_ids,
    blood=None,
):
    "explains assignment for picked pair"
    donor_of_recipient = dict(pairs)
    recipient_of_donor = {
        pair_donor: pair_recipient for pair_recipient, pair_donor in pairs
    }
    if similarity[recipient_index, donor_index] < 0:
        text = (
            f"Пара {recipient_ids[recipient_index]} ← {donor_ids[donor_index]} неможлива: несумісні групи крові"
            f" (схожість {FORBIDDEN})."
        )
        if blood:
            text = (
                f"Пара {recipient_ids[recipient_index]} ← {donor_ids[donor_index]} неможлива: донор групи "
                f"{blood_label(blood['donors'][donor_index])} не підходить реципієнту групи "
                f"{blood_label(blood['recipients'][recipient_index])} (схожість {FORBIDDEN}). HLA-схожість без "
                f"урахування крові була б {blood['hla_similarity'][recipient_index, donor_index]:.1f}%."
            )
        return "warning", text
    if recipient_index not in donor_of_recipient:
        return (
            "warning",
            unmatched_reason(
                recipient_index,
                similarity,
                threshold,
                recipient_of_donor,
                recipient_ids,
                donor_ids,
                blood,
            )["short"],
        )
    if donor_index != donor_of_recipient[recipient_index]:
        current_donor_index = donor_of_recipient[recipient_index]
        return "info", (
            f"Для {recipient_ids[recipient_index]} обрано {donor_ids[current_donor_index]} ({similarity[recipient_index, current_donor_index]:.1f}%); "
            "зараз ви дивитеся іншу пару для порівняння."
        )

    row = similarity[recipient_index]
    best_donor_index = int(np.argmax(row))
    if row[best_donor_index] - row[donor_index] < TOLERANCE:
        return (
            "success",
            "Це найкращий донор для цього реципієнта, і він дістався саме йому.",
        )
    holder = recipient_of_donor.get(best_donor_index)
    if holder is None:
        return "warning", (
            f"Кращий донор {donor_ids[best_donor_index]} ({row[best_donor_index]:.1f}%) вільний, але не "
            "обраний: метод працює неточно, перевірте результат."
        )
    head = (
        f"Для {recipient_ids[recipient_index]} найкращий донор {donor_ids[best_donor_index]} ({row[best_donor_index]:.1f}%), "
        f"але його отримує {recipient_ids[holder]} ({similarity[holder, best_donor_index]:.1f}%), а "
        f"{recipient_ids[recipient_index]} дістається {donor_ids[donor_index]} ({row[donor_index]:.1f}%). "
    )
    if method == "greedy":
        return "info", head + (
            "Жадібний алгоритм бере пари за спаданням схожості, тому пара з вищою схожістю забрала донора раніше."
        )
    forced = forced_assignment(similarity, threshold, recipient_index, best_donor_index)
    difference = forced["total"] - total(similarity, pairs)
    if difference > TOLERANCE:
        return "warning", head + (
            f"Розподіл, де {recipient_ids[recipient_index]} отримує {donor_ids[best_donor_index]}, дає "
            f"більшу суму ({forced['total']:.1f}), тож метод "
            f"«{METHODS[method]}» тут не оптимальний."
        )
    return "info", head + (
        f"Метод «{METHODS[method]}» максимізує суму схожості всіх пар: "
        f"якщо віддати {donor_ids[best_donor_index]} цьому реципієнту, найкраща сума "
        f"стане {forced['total']:.1f} замість {total(similarity, pairs):.1f} "
        f"({difference:+.1f})."
    )


def cover_zeros(cost_matrix):
    "func for algorithm demonstration"
    size = len(cost_matrix)
    row_of_column = [-1] * size

    def try_row(row, seen):
        for column in range(size):
            if cost_matrix[row, column] == 0 and column not in seen:
                seen.add(column)
                if row_of_column[column] == -1 or try_row(row_of_column[column], seen):
                    row_of_column[column] = row
                    return True
        return False

    for row in range(size):
        try_row(row, set())
    matched_rows = {row for row in row_of_column if row != -1}
    visited_rows = {row for row in range(size) if row not in matched_rows}
    visited_cols, stack = set(), list(visited_rows)
    while stack:
        row = stack.pop()
        for column in range(size):
            if cost_matrix[row, column] == 0 and column not in visited_cols:
                visited_cols.add(column)
                next_row = row_of_column[column]
                if next_row != -1 and next_row not in visited_rows:
                    visited_rows.add(next_row)
                    stack.append(next_row)
    covered_rows = [row for row in range(size) if row not in visited_rows]
    covered_cols = sorted(visited_cols)
    pairs = [
        (row_of_column[column], column)
        for column in range(size)
        if row_of_column[column] != -1
    ]
    return pairs, covered_rows, covered_cols


def hungarian_steps(similarity):
    "Hungarian algorithm steps"
    similarity = np.array(similarity, dtype=int)
    size = len(similarity)
    steps = []

    def add(title, text, matrix, rows=(), cols=(), assign=(), zeros=True):
        steps.append(
            dict(
                title=title,
                text=text,
                M=np.array(matrix).copy(),
                rows=list(rows),
                cols=list(cols),
                assign=list(assign),
                zeros=zeros,
            )
        )

    add(
        "Вихідна матриця схожості, %",
        "Рядки - реципієнти, стовпці - донори. Треба вибрати по одній клітинці "
        "з кожного рядка й стовпця так, щоб сума була найбільшою.",
        similarity,
        zeros=False,
    )
    max_value = int(similarity.max())
    cost_matrix = max_value - similarity
    add(
        "Від максимуму до мінімуму",
        f"Алгоритм шукає мінімум, тому рахуємо витрати: {max_value} − схожість. "
        "Тепер найкращі пари мають найменші числа.",
        cost_matrix,
    )
    cost_matrix = cost_matrix - cost_matrix.min(axis=1, keepdims=True)
    add(
        "Редукція рядків",
        "Віднімаємо від кожного рядка його мінімум. У кожному рядку є хоча б один нуль (зелені клітинки).",
        cost_matrix,
    )
    cost_matrix = cost_matrix - cost_matrix.min(axis=0, keepdims=True)
    add(
        "Редукція стовпців",
        "Те саме для стовпців: тепер нуль є і в кожному рядку, і в кожному стовпці.",
        cost_matrix,
    )
    for _ in range(100):
        zero_pairs, covered_rows, covered_cols = cover_zeros(cost_matrix)
        n_lines = len(covered_rows) + len(covered_cols)
        if n_lines >= size:
            add(
                f"Покриття нулів: {n_lines} ліній з {size}",
                "Потрібно рівно n ліній, щоб покрити всі нулі, а це означає, що серед нулів "
                "існує повне призначення (зелені рамки). Воно і є оптимальним.",
                cost_matrix,
                covered_rows,
                covered_cols,
                zero_pairs,
            )
            final = zero_pairs
            break
        add(
            f"Покриття нулів: {n_lines} ліній з {size}",
            "Нулі покриваються меншою кількістю ліній, ніж n, тож повного призначення "
            "з нулів ще нема. Коригуємо матрицю.",
            cost_matrix,
            covered_rows,
            covered_cols,
        )
        uncovered_mask = np.ones((size, size), dtype=bool)
        uncovered_mask[covered_rows, :] = False
        uncovered_mask[:, covered_cols] = False
        min_uncovered = int(cost_matrix[uncovered_mask].min())
        cost_matrix = cost_matrix.copy()
        cost_matrix[uncovered_mask] -= min_uncovered
        for row in covered_rows:
            for column in covered_cols:
                cost_matrix[row, column] += min_uncovered
        add(
            f"Коригування матриці (m = {min_uncovered})",
            f"Найменше непокрите число m = {min_uncovered}. Віднімаємо його від непокритих клітинок "
            "і додаємо до клітинок на перетині двох ліній: з'являються нові нулі.",
            cost_matrix,
        )
    else:
        final = cover_zeros(cost_matrix)[0]
    total_similarity = int(
        sum(
            similarity[recipient_index, donor_index]
            for recipient_index, donor_index in final
        )
    )
    add(
        "Результат",
        f"Обране призначення на вихідній матриці дає суму схожості {total_similarity}.",
        similarity,
        assign=final,
        zeros=False,
    )
    return steps


# ---------------------------------------------------------------- data analysis tab
def blood_table(recipients, donors):
    "Blood groups of recipients and donors + share of donors compatible with each recipient group"
    rows = []
    for blood_type in list(BLOOD) + [None]:
        label = blood_type or "невідома"
        n_recipients_of_type = sum(
            person.get("blood_type") == blood_type for person in recipients
        )
        n_donors_of_type = sum(
            person.get("blood_type") == blood_type for person in donors
        )
        if blood_type is None and n_recipients_of_type == n_donors_of_type == 0:
            continue
        n_compatible = sum(
            (blood_type is None)
            or (not donor.get("blood_type"))
            or (blood_type in BLOOD[donor["blood_type"]])
            for donor in donors
        )
        rows.append(
            {
                "Група": label,
                "Реципієнтів": n_recipients_of_type,
                "Донорів": n_donors_of_type,
                "Сумісних донорів, %": (
                    round(100 * n_compatible / len(donors), 1) if donors else 0.0
                ),
            }
        )
    return pd.DataFrame(rows)
