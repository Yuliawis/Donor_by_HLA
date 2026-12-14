"""
HLA donor matching for recipients Team project;
terminal interface (argparse) with the same features as the Streamlit app (app.py).

All the logic lives in backend.py, so the terminal and the web interface give the same results.
streamlit and plotly are NOT needed here.

Run from the repository root:

    python cli.py results --preset small
    python cli.py results --people data_prep/datasets/medium.json --method auction --threshold 50 --csv out.csv
    python cli.py heatmap --generate 12 15 --seed 42
    python cli.py explain R1 --preset small            # why R1 got its donor
    python cli.py explain R1 D3 --preset small         # compare with another donor
    python cli.py unmatched --preset medium --threshold 70 --recipient R5
    python cli.py murty --preset small -k 5 --diff 2
    python cli.py compare --preset medium
    python cli.py scenario --preset small --remove D2 D4 --add 2
    python cli.py hungarian --random --play            # our Hungarian algorithm step by step
    python cli.py data --preset medium
    python cli.py all --preset small                   # every section one after another

Data options (--people / --preset / --generate) and settings (--method, --threshold, ...)
can be written before or after the command name.
"""

import argparse
import csv
import math
import os
import random
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

import backend
from backend import FORBIDDEN, METHODS, TOLERANCE, total
from data_prep.generator import PRESETS, FrequencyError, generate_people
from data_prep.person import PersonError
from matching import hungarian_trace
from matching.common import build_cost, get_random_similarity_matrix
from matching.murty_algorithm import backups, k_best
from scoring.similarity import similarity_matrix

KIND_NAMES = {
    "blood": "несумісна кров",
    "threshold": "нижче порогу",
    "taken": "донори зайняті",
    "inconsistent": "збій методу",
    "no_donors": "немає донорів",
}
LEVEL_MARK = {"success": "[OK]", "info": "[i]", "warning": "[!]"}
USE_COLOR = False


# ---------------------------------------------------------------- printing helpers
def width(text):
    "Width of a string in terminal cells (combining marks take no space)"
    return sum(0 if unicodedata.combining(char) else 1 for char in str(text))


def pad(text, size, right=False):
    text = str(text)
    fill = " " * max(size - width(text), 0)
    return fill + text if right else text + fill


def color(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def title(text):
    print()
    print(color(text, "1;36"))
    print(color("─" * max(width(text), 20), "36"))


def plain(text):
    "Markdown from backend explanations -> plain text"
    return str(text).replace("**", "")


def table(rows, columns=None, numeric=()):
    "Print a list of dicts as an aligned table"
    if not rows:
        print("(порожньо)")
        return
    columns = columns or list(rows[0])
    cells = [["—" if row.get(col) is None else str(row.get(col)) for col in columns] for row in rows]
    sizes = [max([width(col)] + [width(line[index]) for line in cells]) for index, col in enumerate(columns)]
    print("  ".join(color(pad(col, size), "1") for col, size in zip(columns, sizes)))
    print("  ".join("─" * size for size in sizes))
    for line in cells:
        print("  ".join(pad(cell, size, col in numeric) for cell, size, col in zip(line, sizes, columns)))


def df_rows(df):
    return df.to_dict("records") if not df.empty else []


def write_csv(path, rows):
    if not rows:
        print("Нічого зберігати: таблиця порожня.")
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Збережено: {path}")


# ---------------------------------------------------------------- data + settings
def load_data(args):
    "(recipients, donors) as dicts from --people / --preset / --generate (default: preset small)"
    if args.people:
        recipients, donors = backend.people_from_bytes(Path(args.people).read_bytes())
        source = args.people
    elif args.generate:
        n_recipients, n_donors = args.generate
        if n_recipients < 1 or n_donors < 1:
            raise ValueError("--generate: кількість реципієнтів і донорів має бути >= 1")
        recipients, donors = backend.split_people(
            generate_people(n_recipients, n_donors, args.seed, missing_rate=args.missing_rate)
        )
        source = f"згенеровано {n_recipients}×{n_donors}, seed {args.seed}"
    else:
        preset_name = args.preset or "small"
        path = backend.DATASETS_FOLDER / f"{preset_name}.json"
        if not path.exists():
            raise ValueError(f"набору {path} немає; створіть його: python -m data_prep.Cli generate --preset {preset_name}")
        recipients, donors = backend.people_from_bytes(path.read_bytes())
        source = f"готовий набір {preset_name}"
    if args.max_recipients is not None:
        recipients = recipients[: args.max_recipients]
    if args.max_donors is not None:
        donors = donors[: args.max_donors]
    if args.save_data:
        Path(args.save_data).write_bytes(backend.people_to_json(recipients + donors))
        print(f"Поточні дані збережено: {args.save_data}")
    return recipients, donors, source


def sim(recipients, donors, weights, check_blood):
    "Same as backend.sim_matrix, without the streamlit cache"
    matrix = similarity_matrix(recipients, donors, backend.effective_weights(weights), check_blood=check_blood)
    return np.round(np.asarray(matrix, dtype=float), 6)


class Context:
    "Everything the GUI computes once in the main script: matrix, pairs, ids, blood info"

    def __init__(self, args):
        self.args = args
        self.recipients, self.donors, self.source = load_data(args)
        self.method, self.threshold, self.check_blood = args.method, args.threshold, not args.no_blood_check
        self.weights = {"A": args.weights[0], "B": args.weights[1], "DRB1": args.weights[2]}
        self.similarity = sim(self.recipients, self.donors, self.weights, self.check_blood)
        self.hla_similarity = (
            sim(self.recipients, self.donors, self.weights, False) if (self.similarity < 0).any() else self.similarity
        )
        self.blood = backend.blood_context(self.recipients, self.donors, self.similarity, self.hla_similarity)
        self.pairs, self.elapsed = backend.solve_pairs(self.similarity, self.method, self.threshold)
        self.donor_of_recipient = dict(self.pairs)
        self.recipient_of_donor = {j: i for i, j in self.pairs}
        self.recipient_ids = [p["id"] for p in self.recipients]
        self.donor_ids = [p["id"] for p in self.donors]

    def recipient_index(self, person_id):
        if person_id not in self.recipient_ids:
            raise ValueError(f"реципієнта {person_id} немає в даних")
        return self.recipient_ids.index(person_id)

    def donor_index(self, person_id):
        if person_id not in self.donor_ids:
            raise ValueError(f"донора {person_id} немає в даних")
        return self.donor_ids.index(person_id)


def summary(ctx):
    "Header metrics (same as the five metrics at the top of the GUI)"
    n_recipients, n_donors = len(ctx.recipients), len(ctx.donors)
    title("Підбір донорів за HLA-алелями")
    print(f"Дані: {ctx.source}")
    weights = ctx.weights
    print(
        f"Метод: {METHODS[ctx.method]} | поріг: {ctx.threshold:g}% | кров: {'так' if ctx.check_blood else 'ні'} | "
        f"ваги A/B/DR: {weights['A']:g}/{weights['B']:g}/{weights['DRB1']:g}"
    )
    if not weights["DRB1"] > weights["B"] > weights["A"]:
        print("Ваги не відповідають порядку DR > B > A.")
    sum_similarity = total(ctx.similarity, ctx.pairs)
    print()
    threshold_label = f"Пар із схожістю ≥ {ctx.threshold:g}%:"
    time_label = f"Час ({METHODS[ctx.method]}):"
    size = max(width(threshold_label), width(time_label), 26)
    print(f"{pad('Реципієнтів / донорів:', size)} {n_recipients} / {n_donors}")
    print(f"{pad(threshold_label, size)} {len(ctx.pairs)} з {n_recipients}")
    print(f"{pad('Сума схожості:', size)} {sum_similarity:.0f}")
    average = f"{sum_similarity / len(ctx.pairs):.1f}%" if ctx.pairs else "—"
    print(f"{pad('Середня схожість:', size)} {average}")
    print(f"{pad(time_label, size)} {ctx.elapsed * 1000:.2f} мс")
    if ctx.check_blood:
        print(
            f"Група крові: несумісних пар {(ctx.similarity < 0).sum():,} з {ctx.similarity.size:,} "
            f"({100 * (ctx.similarity < 0).mean():.0f}%), вони позначені {FORBIDDEN}."
        )
    if n_recipients > n_donors:
        print(
            f"Реципієнтів ({n_recipients}) більше, ніж донорів ({n_donors}): щонайменше "
            f"{n_recipients - n_donors} реципієнтів лишаться без донора."
        )


# ---------------------------------------------------------------- 1. results
def cmd_results(ctx):
    args = ctx.args
    title("Результати")
    if args.backups > 0:
        backups_by_recipient = backups(ctx.similarity, args.k, ctx.threshold, args.backups + 1)
    else:
        backups_by_recipient = [[] for _ in ctx.recipients]
    rows = df_rows(
        backend.results_table(ctx.similarity, ctx.recipients, ctx.donors, ctx.pairs, backups_by_recipient, args.backups)
    )
    if not rows:
        print("Жодна пара не пройшла поріг. Зменште поріг (--threshold).")
    else:
        table(rows, numeric={"Схожість, %"})
        if getattr(args, "csv", None):
            write_csv(args.csv, rows)
    if ctx.pairs and len(ctx.pairs) < len(ctx.recipients):
        print(
            f"\n{len(ctx.recipients) - len(ctx.pairs)} реципієнт(ів) без донора: причини - "
            "python cli.py unmatched (з тими самими параметрами)."
        )


# ---------------------------------------------------------------- 2. heatmap
def heat_cell(value):
    "Background colour by similarity, like the Viridis heatmap in the GUI"
    if not USE_COLOR:
        return ""
    if value < 0:
        return "100;30"
    palette = ["45;97", "44;97", "46;30", "42;30", "103;30"]
    return palette[min(int(value // 20), 4)]


def cmd_heatmap(ctx):
    args = ctx.args
    n_recipients, n_donors = ctx.similarity.shape
    row_start, col_start = max(args.row_start, 0), max(args.col_start, 0)
    row_end, col_end = min(row_start + args.rows, n_recipients), min(col_start + args.cols, n_donors)
    title(f"Теплова карта: рядки {row_start + 1}–{row_end} з {n_recipients}, стовпці {col_start + 1}–{col_end} з {n_donors}")
    if row_start >= n_recipients or col_start >= n_donors:
        print("Вікно поза межами матриці.")
        return
    labels = [
        ctx.recipient_ids[i] + (" ⚠" if i not in ctx.donor_of_recipient else "") for i in range(row_start, row_end)
    ]
    label_size = max(width(label) for label in labels + ["Реципієнти"])
    cell = max(6, max(width(ctx.donor_ids[j]) for j in range(col_start, col_end)) + 1)
    print(pad("", label_size) + "".join(pad(ctx.donor_ids[j], cell, True) for j in range(col_start, col_end)))
    for i, label in zip(range(row_start, row_end), labels):
        line = pad(label, label_size)
        for j in range(col_start, col_end):
            value = ctx.similarity[i, j]
            text = "✗" if value < 0 else f"{value:.0f}"
            if ctx.donor_of_recipient.get(i) == j:
                text = f"[{text}]"
                shown = pad(text, cell, True)
                line += color(shown, "1;31") if not USE_COLOR else color(shown, "1;97;41")
            else:
                shown = pad(text, cell, True)
                line += color(shown, heat_cell(value)) if USE_COLOR else shown
        print(line)
    print("\n[число] - обрані пари; число - схожість у %; ✗ - несумісні групи крові; ⚠ - донора не знайдено.")
    if row_end < n_recipients or col_end < n_donors:
        print("Інші частини матриці: --row-start / --col-start, розмір вікна: --rows / --cols.")


# ---------------------------------------------------------------- 3. explain a pair
def cmd_explain(ctx):
    args = ctx.args
    i = ctx.recipient_index(args.recipient)
    if args.donor:
        j = ctx.donor_index(args.donor)
    else:
        j = int(ctx.donor_of_recipient.get(i, int(np.argmax(ctx.similarity[i]))))
    recipient, donor = ctx.recipients[i], ctx.donors[j]
    title(f"Пояснення пари {ctx.recipient_ids[i]} ← {ctx.donor_ids[j]}")
    print(f"Реципієнт {ctx.recipient_ids[i]}: кров {backend.blood_label(recipient)}, HLA {backend.short_hla(recipient)}")
    print(f"Донор {ctx.donor_ids[j]}: кров {backend.blood_label(donor)}, HLA {backend.short_hla(donor)}")
    value = ctx.similarity[i, j]
    print(f"Схожість пари: {f'{value:.1f}%' if value >= 0 else f'{FORBIDDEN} (кров)'}")
    print(f"HLA-схожість без урахування крові: {ctx.hla_similarity[i, j]:.1f}%")
    if value < 0:
        print(
            color("[!] ", "31")
            + f"Донор групи {backend.blood_label(donor)} не може віддати орган реципієнту групи "
            f"{backend.blood_label(recipient)}: пара отримує {FORBIDDEN} і ніколи не обирається."
        )
    elif ctx.check_blood:
        skipped = not (recipient.get("blood_type") and donor.get("blood_type"))
        print(
            color("[OK] ", "32")
            + f"Групи крові сумісні: {backend.blood_label(donor)} → {backend.blood_label(recipient)}"
            + (" (одну з груп не вказано, перевірку пропущено)" if skipped else "")
            + "."
        )
    print()
    table(backend.breakdown(recipient, donor, ctx.weights), numeric={"Частка ваги", "Внесок, п.п."})
    print(
        "\nБали за алель: ✓✓ = 2 (збіг двох полів), ✓ = 1 (збіг групи), ✗ = 0. Для кожного локуса береться "
        "краще з двох зіставлень (пряме або навхрест). Відсутній локус дає 0 балів."
    )
    level, text = backend.explain_pair(
        i, j, ctx.similarity, ctx.threshold, ctx.pairs, ctx.method, ctx.recipient_ids, ctx.donor_ids, ctx.blood
    )
    print("\nЧому саме цей донор?")
    print(f"{LEVEL_MARK[level]} {text}")


# ---------------------------------------------------------------- 4. recipients without a donor
def cmd_unmatched(ctx):
    args = ctx.args
    title("Реципієнти без донора")
    unmatched = [i for i in range(len(ctx.recipients)) if i not in ctx.donor_of_recipient]
    if not unmatched:
        print("Усі реципієнти отримали донорів.")
        return
    reasons = {
        i: backend.unmatched_reason(
            i, ctx.similarity, ctx.threshold, ctx.recipient_of_donor, ctx.recipient_ids, ctx.donor_ids, ctx.blood
        )
        for i in unmatched
    }
    counts = Counter(reason["kind"] for reason in reasons.values())
    print(" | ".join(f"{KIND_NAMES[kind].capitalize()}: {count}" for kind, count in counts.most_common()))
    print()
    rows = []
    for i in unmatched:
        reason = reasons[i]
        best = reason["best"]
        best_hla, best_hla_score, blocked = backend.best_by_hla(i, ctx.similarity, ctx.blood)
        rows.append(
            {
                "Реципієнт": ctx.recipient_ids[i],
                "Кров": backend.blood_label(ctx.recipients[i]),
                "HLA (A·B·DR)": backend.short_hla(ctx.recipients[i]),
                "Найкращий донор": ctx.donor_ids[best] if best is not None else "—",
                "Найкраща схожість, %": round(float(ctx.similarity[i, best]), 1) if best is not None else None,
                "Найкращий за HLA без крові": f"{ctx.donor_ids[best_hla]} ({best_hla_score:.1f}%, кров ✗)" if blocked else "—",
                "Тип причини": KIND_NAMES[reason["kind"]],
            }
        )
    table(rows, numeric={"Найкраща схожість, %"})
    if getattr(args, "csv", None):
        write_csv(args.csv, [dict(row, Причина=reasons[i]["short"]) for row, i in zip(rows, unmatched)])

    selected = [ctx.recipient_index(args.recipient)] if getattr(args, "recipient", None) else unmatched
    if getattr(args, "recipient", None) and selected[0] not in reasons:
        print(f"\n{args.recipient} має донора {ctx.donor_ids[ctx.donor_of_recipient[selected[0]]]}: див. python cli.py explain {args.recipient}")
        return
    print("\nДетальні пояснення:")
    for i in selected:
        print()
        for line in backend.unmatched_details(
            i, ctx.similarity, ctx.threshold, ctx.pairs, ctx.method, ctx.recipient_ids, ctx.donor_ids, ctx.blood
        ):
            print(plain(line))


# ---------------------------------------------------------------- 5. Murty alternatives
def cmd_murty(ctx):
    args = ctx.args
    title("Альтернативи (Мерті)")
    distributions = k_best(ctx.similarity, args.k, ctx.threshold)
    print(f"Запитано k = {args.k} найкращих розподілів, модуль Мерті повернув {len(distributions)}.")
    if not distributions:
        return
    if len(distributions) < args.k:
        print("Розподілів менше, ніж запитано.")
    best_total = distributions[0]["total"]
    table(
        [
            {
                "№": number + 1,
                "Сума схожості": round(d["total"], 1),
                "Пар": d["n_matched"],
                "Δ до найкращого": round(d["total"] - best_total, 1),
            }
            for number, d in enumerate(distributions)
        ],
        numeric={"№", "Сума схожості", "Пар", "Δ до найкращого"},
    )
    optimal_pairs, _ = backend.solve_pairs(ctx.similarity, "hungarian", ctx.threshold)
    if abs(best_total - total(ctx.similarity, optimal_pairs)) > TOLERANCE:
        print("[!] Перший розподіл Мерті не збігається з оптимумом угорського алгоритму.")
    if any(distributions[p]["total"] < distributions[p + 1]["total"] - TOLERANCE for p in range(len(distributions) - 1)):
        print("[!] Розподіли Мерті не впорядковані від кращого до гіршого.")
    if len(distributions) < 2:
        if args.diff:
            print("Знайдено лише один розподіл, тому --diff нема з чим порівнювати.")
        return
    shown = [args.diff] if args.diff else range(2, len(distributions) + 1)
    for number in shown:
        if not 2 <= number <= len(distributions):
            raise ValueError(f"--diff має бути від 2 до {len(distributions)}")
        base, alternative = distributions[0]["pairs"], distributions[number - 1]["pairs"]
        print(f"\nВідмінності розподілу №{number} від №1:")

        def donor_name(j):
            return ctx.donor_ids[j] if j is not None else "—"

        table(
            [
                {
                    "Реципієнт": ctx.recipient_ids[i],
                    "У розподілі №1": donor_name(base[i]),
                    f"У розподілі №{number}": donor_name(alternative[i]),
                }
                for i in range(len(ctx.recipients))
                if base[i] != alternative[i]
            ]
        )


# ---------------------------------------------------------------- 6. methods comparison
def cmd_compare(ctx):
    title("Порівняння методів")
    rows = []
    for key, name in METHODS.items():
        best_time, found = 1e9, []
        for _ in range(ctx.args.repeat):
            found, elapsed = backend.solve_pairs(ctx.similarity, key, ctx.threshold)
            best_time = min(best_time, elapsed)
        sum_similarity = total(ctx.similarity, found)
        rows.append(
            {
                "Метод": name,
                "Сума схожості": round(sum_similarity, 1),
                "Пар": len(found),
                "Середня схожість, %": round(sum_similarity / len(found), 1) if found else 0.0,
                "Час, мс": round(best_time * 1000, 3),
            }
        )
    table(rows, numeric={"Сума схожості", "Пар", "Середня схожість, %", "Час, мс"})
    for column in ("Сума схожості", "Час, мс"):
        print(f"\n{column}:")
        top = max(row[column] for row in rows) or 1
        for row in rows:
            bar = "█" * max(1, round(30 * row[column] / top)) if row[column] > 0 else ""
            print(f"  {pad(row['Метод'], 11)} {bar} {row[column]}")
    if getattr(ctx.args, "csv", None):
        write_csv(ctx.args.csv, rows)


# ---------------------------------------------------------------- 7. donor scenarios
def cmd_scenario(ctx):
    args = ctx.args
    title("Сценарії: що буде, якщо донори випадуть або прийдуть нові")
    rng = random.Random(args.scenario_seed)
    removed = list(dict.fromkeys(args.remove or []))  # without repeats, order kept
    for person_id in removed:
        ctx.donor_index(person_id)
    for _ in range(args.drop_random):
        assigned = [ctx.donor_ids[j] for _, j in ctx.pairs if ctx.donor_ids[j] not in removed]
        if assigned:
            removed.append(rng.choice(assigned))
    extra = [
        backend.new_donor(number, rng.randrange(1_000_000), args.missing_rate) for number in range(1, args.add + 1)
    ]
    if removed:
        print(f"Донори, що випали: {', '.join(removed)}")
    if extra:
        print(f"Прийшли нові донори: {', '.join(d['id'] for d in extra)}")
    if not removed and not extra:
        print("Змін немає: задайте --remove ID..., --drop-random N або --add N.")
    scenario_donors = [p for p in ctx.donors + extra if p["id"] not in removed]
    if not scenario_donors:
        print("Після змін не залишилось жодного донора.")
        return
    n_recipients = len(ctx.recipients)
    if len(scenario_donors) < n_recipients:
        print(f"Після змін донорів ({len(scenario_donors)}) менше, ніж реципієнтів ({n_recipients}).")
    new_similarity = sim(ctx.recipients, scenario_donors, ctx.weights, ctx.check_blood)
    new_pairs, _ = backend.solve_pairs(new_similarity, ctx.method, ctx.threshold)
    before = {ctx.recipient_ids[i]: (ctx.donor_ids[j], ctx.similarity[i, j]) for i, j in ctx.pairs}
    after = {ctx.recipient_ids[i]: (scenario_donors[j]["id"], new_similarity[i, j]) for i, j in new_pairs}
    rows = []
    for recipient_id in ctx.recipient_ids:
        was, now = before.get(recipient_id), after.get(recipient_id)
        if was and now:
            change = "без змін" if was[0] == now[0] else "інший донор"
        elif now:
            change = "отримав донора"
        elif was:
            change = "втратив донора"
        else:
            change = "без змін"
        rows.append(
            {
                "Реципієнт": recipient_id,
                "Було": f"{was[0]} ({was[1]:.0f}%)" if was else "—",
                "Стало": f"{now[0]} ({now[1]:.0f}%)" if now else "—",
                "Зміна": change if change == "без змін" else color(change, "1;33"),
            }
        )
    changed = sum(1 for row in rows if "без змін" not in row["Зміна"])
    new_total, old_total = total(new_similarity, new_pairs), total(ctx.similarity, ctx.pairs)
    print(f"\nЗмінилось пар: {changed}")
    print(f"Сума схожості: {new_total:.0f} ({new_total - old_total:+.0f})")
    print(f"Пар після змін: {len(new_pairs)} ({len(new_pairs) - len(ctx.pairs):+d})\n")
    table(rows if args.all_rows else [r for r in rows if "без змін" not in r["Зміна"]] or rows)
    if not args.all_rows and changed:
        print("(показано лише змінені пари; усі рядки: --all-rows)")
    if extra:
        print("\nНові донори:")
        table([{"ID": d["id"], "Кров": backend.blood_label(d), "HLA (A·B·DR)": backend.short_hla(d)} for d in extra])


# ---------------------------------------------------------------- 8. Hungarian step by step
def _num(value):
    if np.isinf(value):
        return "∞"
    value = float(value)
    return str(int(round(value))) if abs(value - round(value)) < 1e-9 else f"{value:.1f}"


def _changed(state, before, key, index):
    "Did state[key][index] change since the previous step"
    if before is None or key not in state or key not in before:
        return False
    old, new = before[key][index], state[key][index]
    if isinstance(new, (bool, np.bool_)):
        return bool(old) != bool(new)
    if np.isinf(old) and np.isinf(new):
        return False
    return abs(float(old) - float(new)) > 1e-9


def print_trace_step(steps, index, cost, recipient_ids, donor_ids):
    "One step of matching/hungarian_trace.py: cost with u, v and the arrays of the code"
    step = steps[index]
    state, kind = step["state"], step["kind"]
    before = steps[index - 1]["state"] if index > 0 else None
    step_title, text = hungarian_trace.describe(step, recipient_ids, donor_ids)
    phase = state.get("r")
    where = f"фаза {phase + 1}/{len(recipient_ids)}" if phase is not None else (
        "підготовка" if kind == "build" else "відповідь")
    print()
    print(color(f"Крок {index + 1}/{len(steps)} · {where} · {step_title}", "1;36"))
    print(text)

    n, n_cols = cost.shape
    labels = [hungarian_trace.column_label(col, recipient_ids, donor_ids) for col in range(n_cols)]
    u, v, col_of_row = state["u"], state["v"], state["col_of_row"]
    d, r_old, better = state.get("d"), state.get("r_old"), state.get("better")
    chain = set(map(tuple, state.get("chain", [])))
    settled = state.get("settled")
    finish = d if kind in ("found", "potentials") else None
    same_phase = before is not None and before.get("r") == phase

    values = []
    if "max_dist" in state:
        values.append(f"max_dist = {_num(state['max_dist'])}")
    if r_old is not None and kind in ("pick", "relax"):
        values.append(f"r_old = {'-1 (вільний)' if r_old == -1 else recipient_ids[r_old]}")
    if d is not None and kind in ("pick", "relax", "found"):
        values.append(f"d = {labels[d]}")
    if values:
        print(color("   ".join(values), "33"))

    # cells as (text, colour code)
    def cost_cell(i, j):
        value = cost[i, j]
        text = "∞" if np.isinf(value) else f"{_num(value)}/{_num(value - u[i] - v[j])}"
        code = "90" if np.isinf(value) else ""
        if not np.isinf(value) and abs(value - u[i] - v[j]) < 1e-9:
            code = "32"
        if better is not None and r_old is not None and i == r_old and better[j]:
            code = "30;43"
        if (i, j) in chain:
            text, code = f"{{{text}}}", "1;35"
        if col_of_row[i] == j:
            text, code = f"[{text}]", "1;32"
        if kind in ("pick", "found") and i == phase and j == d:
            code = "1;30;43"
        return text, code

    rows = [("", [(label, "1;33" if (d == j and kind in ("pick", "relax", "found")) else "1")
                  for j, label in enumerate(labels)], ("u", "1"), ("col_of_row", "1"))]
    rows.append(("v", [(_num(v[j]), "1;33" if _changed(state, before, "v", j) else "")
                       for j in range(n_cols)], ("", ""), ("", "")))
    for i in range(n):
        target = "—" if col_of_row[i] == -1 else labels[col_of_row[i]]
        rows.append((
            recipient_ids[i] + (" ◄" if i == phase and kind != "decode" else ""),
            [cost_cell(i, j) for j in range(n_cols)],
            (_num(u[i]), "1;33" if _changed(state, before, "u", i) else ""),
            (target, "1;33" if _changed(state, before, "col_of_row", i) else ""),
        ))
    arrays = []
    if "dist" in state:
        arrays.append(("dist", [(_num(x), "1;33" if same_phase and _changed(state, before, "dist", j) else "")
                                for j, x in enumerate(state["dist"])]))
    if "new_dist" in state:
        arrays.append(("new_dist", [(_num(x), "30;43" if better[j] else "90")
                                    for j, x in enumerate(state["new_dist"])]))
    if "prev" in state:
        arrays.append(("prev", [(recipient_ids[int(x)], "1;33" if same_phase and _changed(state, before, "prev", j) else "")
                                for j, x in enumerate(state["prev"])]))
    if settled is not None:
        arrays.append(("settled", [("◆" if j == finish else ("●" if x else "·"), "1;33" if x or j == finish else "90")
                                   for j, x in enumerate(settled)]))
    arrays.append(("row_of_col", [("—" if x == -1 else recipient_ids[int(x)],
                                   "1;33" if _changed(state, before, "row_of_col", j) else "")
                                  for j, x in enumerate(state["row_of_col"])]))

    label_size = max(width(row[0]) for row in rows + arrays) + 1
    cell = max(width(text) for row in rows[2:] for text, _ in row[1]) if n else 4
    cell = max(cell, max(width(x) for x in labels), max(width(t) for _, arr in arrays for t, _ in arr)) + 2
    u_size = max(4, max(width(row[2][0]) for row in rows) + 2)

    def line(label, cells, u_cell=("", ""), tail=("", "")):
        out = pad(label, label_size) + color(pad(u_cell[0], u_size, True), u_cell[1] or "0")
        out += "".join(color(pad(text, cell, True), code) if code else pad(text, cell, True) for text, code in cells)
        if tail[0]:
            out += "   " + (color(tail[0], tail[1]) if tail[1] else tail[0])
        print(out)

    print(color("cost/зведена вартість (cost − u − v); [..] - пара, {..} - ланцюжок, жовте - змінилося", "90"))
    for label, cells, u_cell, tail in rows:
        line(label, cells, u_cell, tail)
    print(pad("", label_size) + "─" * (u_size + cell * n_cols))
    for label, cells in arrays:
        line(label, cells)



def cmd_hungarian(ctx):
    args = ctx.args
    n_rows, n_cols = args.size
    title(f"Покрокова робота угорського алгоритму (matching/hungarian_algorithm.py), поріг {ctx.threshold:g}%")
    if not (1 <= n_rows <= 8 and 1 <= n_cols <= 10):
        raise ValueError("--size: від 1 до 8 реципієнтів і від 1 до 10 донорів")
    n_recipients, n_donors = ctx.similarity.shape
    if args.random:
        matrix = get_random_similarity_matrix(n_rows, n_cols, args.demo_seed)
        recipient_labels = [f"R{i + 1}" for i in range(n_rows)]
        donor_labels = [f"D{i + 1}" for i in range(n_cols)]
        print(f"Випадкова матриця {n_rows}×{n_cols} (seed {args.demo_seed}).")
    else:
        n_rows, n_cols = min(n_rows, n_recipients), min(n_cols, n_donors)
        matrix = ctx.similarity[:n_rows, :n_cols]
        recipient_labels, donor_labels = ctx.recipient_ids[:n_rows], ctx.donor_ids[:n_cols]
        print(f"Матриця: перші {n_rows}×{n_cols} з поточних даних (--random - випадкова).")
    steps, _ = hungarian_trace.trace(matrix, ctx.threshold)
    cost = build_cost(matrix, ctx.threshold)
    if args.step is not None:
        if not 1 <= args.step <= len(steps):
            raise ValueError(f"--step має бути від 1 до {len(steps)}")
        print_trace_step(steps, args.step - 1, cost, recipient_labels, donor_labels)
        return
    for index in range(len(steps)):
        print_trace_step(steps, index, cost, recipient_labels, donor_labels)
        if args.play and index < len(steps) - 1:
            time.sleep(args.delay)


# ---------------------------------------------------------------- 9. data overview
def cmd_data(ctx):
    title("Дані: групи крові")
    rows = df_rows(backend.blood_table(ctx.recipients, ctx.donors))
    table(rows, numeric={"Реципієнтів", "Донорів", "Сумісних донорів, %"})
    top = max([max(r["Реципієнтів"], r["Донорів"]) for r in rows] + [1])
    print()
    for row in rows:
        print(f"  {pad(row['Група'], 9)} R {'█' * round(30 * row['Реципієнтів'] / top)} {row['Реципієнтів']}")
        print(f"  {pad('', 9)} D {'▒' * round(30 * row['Донорів'] / top)} {row['Донорів']}")
    missing = Counter(
        locus
        for person in ctx.recipients + ctx.donors
        for locus in backend.LOCI
        if not backend.hla_of(person).get(locus)
    )
    if missing:
        print("\nВідсутні локуси: " + ", ".join(f"{backend.LOCUS_LABEL[l]}: {n}" for l, n in missing.items()))


def cmd_all(ctx):
    for command in (cmd_results, cmd_heatmap, cmd_unmatched, cmd_murty, cmd_compare, cmd_data):
        command(ctx)


# ---------------------------------------------------------------- argparse
def common_parser(suppress=False):
    """Data options and settings shared by every command (the GUI sidebar).
    The copy attached to subcommands uses SUPPRESS defaults, so it does not overwrite
    options written before the command name."""
    parser = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS if suppress else None)

    def d(value):
        return argparse.SUPPRESS if suppress else value

    data = parser.add_argument_group("дані (як у бічній панелі GUI)")
    source = data.add_mutually_exclusive_group()
    source.add_argument("--people", metavar="FILE", help="JSON-файл людей (id на R - реципієнти, на D - донори)")
    source.add_argument("--preset", choices=list(PRESETS), help="готовий набір з data_prep/datasets (за замовчуванням small)")
    source.add_argument("--generate", nargs=2, type=int, metavar=("N", "M"), help="згенерувати N реципієнтів і M донорів")
    data.add_argument("--seed", type=int, default=d(42), help="seed для --generate (за замовчуванням 42)")
    data.add_argument("--missing-rate", type=float, default=d(0.0), help="ймовірність відсутнього локуса, 0..1")
    data.add_argument("--max-recipients", type=int, metavar="N", help="взяти лише перших N реципієнтів")
    data.add_argument("--max-donors", type=int, metavar="M", help="взяти лише перших M донорів")
    data.add_argument("--save-data", metavar="FILE", help="зберегти поточні дані у JSON")

    settings = parser.add_argument_group("налаштування")
    settings.add_argument("--method", choices=list(METHODS), default=d("hungarian"), help="метод (за замовчуванням hungarian)")
    settings.add_argument("--threshold", type=float, default=d(50), help="мінімальний поріг схожості, %% (за замовчуванням 50)")
    settings.add_argument("--no-blood-check", action="store_true", help="не враховувати групу крові")
    settings.add_argument(
        "--weights", nargs=3, type=float, default=d([1.0, 2.0, 3.0]), metavar=("A", "B", "DR"), help="ваги локусів (1 2 3)"
    )
    settings.add_argument("-k", type=int, default=d(5), help="k для алгоритму Мерті (за замовчуванням 5)")
    settings.add_argument("--backups", type=int, default=d(3), help="резервних донорів на реципієнта (за замовчуванням 3)")
    settings.add_argument("--no-color", action="store_true", help="без кольорів (за замовчуванням кольори вмикаються лише в терміналі)")
    return parser


def make_parser():
    common, sub_common = common_parser(), common_parser(suppress=True)
    parser = argparse.ArgumentParser(
        description="Підбір донорів за HLA-алелями: усі можливості GUI у терміналі",
        parents=[common],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Приклад: python cli.py results --preset small --threshold 50",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="КОМАНДА")

    def add(name, help_text, func):
        sub = commands.add_parser(name, help=help_text, description=help_text, parents=[sub_common])
        sub.set_defaults(func=func)
        return sub

    sub = add("results", "таблиця пар: донор, схожість, A-B-DR, кров, резервні донори", cmd_results)
    sub.add_argument("--csv", metavar="FILE", help="зберегти таблицю в CSV")

    sub = add("heatmap", "теплова карта матриці схожості з обраними парами", cmd_heatmap)
    sub.add_argument("--rows", type=int, default=20, help="рядків у вікні (20)")
    sub.add_argument("--cols", type=int, default=12, help="стовпців у вікні (12)")
    sub.add_argument("--row-start", type=int, default=0, help="перший рядок вікна (з 0)")
    sub.add_argument("--col-start", type=int, default=0, help="перший стовпець вікна (з 0)")

    sub = add("explain", "розбивка пари по локусах і алелях та «чому саме цей донор»", cmd_explain)
    sub.add_argument("recipient", help="id реципієнта, напр. R1")
    sub.add_argument("donor", nargs="?", help="id донора (за замовчуванням - призначений або найкращий)")

    sub = add("unmatched", "реципієнти без донора і причини", cmd_unmatched)
    sub.add_argument("--recipient", metavar="ID", help="детальне пояснення лише для цього реципієнта")
    sub.add_argument("--csv", metavar="FILE", help="зберегти таблицю в CSV")

    sub = add("murty", "k найкращих розподілів (алгоритм Мерті) і їх відмінності", cmd_murty)
    sub.add_argument("--diff", type=int, metavar="N", help="показати відмінності лише розподілу №N від №1")

    sub = add("compare", "порівняння методів: сума схожості, кількість пар, час", cmd_compare)
    sub.add_argument("--repeat", type=int, default=3, help="скільки разів запускати кожен метод (3), береться найкращий час")
    sub.add_argument("--csv", metavar="FILE", help="зберегти таблицю в CSV")

    sub = add("scenario", "що зміниться, якщо донори випадуть або прийдуть нові", cmd_scenario)
    sub.add_argument("--remove", nargs="+", metavar="ID", help="id донорів, що випали")
    sub.add_argument("--drop-random", type=int, default=0, metavar="N", help="випадково вилучити N призначених донорів")
    sub.add_argument("--add", type=int, default=0, metavar="N", help="додати N нових згенерованих донорів")
    sub.add_argument("--scenario-seed", type=int, help="seed для випадкових змін (за замовчуванням випадковий)")
    sub.add_argument("--all-rows", action="store_true", help="показати всіх реципієнтів, а не лише змінених")

    sub = add("hungarian", "покроково: як працює наш угорський алгоритм (u, v, dist, prev, settled)", cmd_hungarian)
    sub.add_argument("--size", nargs=2, type=int, default=[4, 5], metavar=("N", "M"), help="розмір матриці (4 5)")
    sub.add_argument("--random", action="store_true", help="випадкова матриця замість перших N×M з даних")
    sub.add_argument("--demo-seed", type=int, default=7, help="seed випадкової матриці (7)")
    sub.add_argument("--step", type=int, metavar="N", help="показати лише крок N (з 1)")
    sub.add_argument("--play", action="store_true", help="показувати кроки з паузою (автоплей)")
    sub.add_argument("--delay", type=float, default=1.4, help="пауза між кроками для --play, с (1.4)")

    add("data", "огляд даних: групи крові, сумісність, відсутні локуси", cmd_data)

    sub = add("all", "усі розділи поспіль (results, heatmap, unmatched, murty, compare, data)", cmd_all)
    sub.set_defaults(rows=20, cols=12, row_start=0, col_start=0, recipient=None, diff=None, repeat=3, csv=None)
    return parser


MAX_GENERATE = 5000


def check_args(args):
    "Reject values that would silently give wrong results. Raises ValueError with a clear message."
    if not 0 <= args.threshold <= 100:
        raise ValueError("--threshold має бути від 0 до 100")
    if args.k < 1 or args.backups < 0:
        raise ValueError("-k має бути >= 1, --backups >= 0")
    if not all(math.isfinite(w) and w >= 0 for w in args.weights) or sum(args.weights) == 0:
        raise ValueError("--weights: ваги мають бути скінченними числами >= 0, і хоча б одна з них > 0")
    if args.generate and max(args.generate) > MAX_GENERATE:
        raise ValueError(f"--generate: не більше {MAX_GENERATE} реципієнтів і донорів")
    at_least_one = {
        "--max-recipients": args.max_recipients,
        "--max-donors": args.max_donors,
        "--repeat": getattr(args, "repeat", None),
        "--rows": getattr(args, "rows", None),
        "--cols": getattr(args, "cols", None),
    }
    for option, value in at_least_one.items():
        if value is not None and value < 1:
            raise ValueError(f"{option} має бути >= 1")
    if getattr(args, "delay", 0) < 0:
        raise ValueError("--delay має бути >= 0")


def main(argv=None):
    global USE_COLOR
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    args = make_parser().parse_args(argv)
    USE_COLOR = sys.stdout.isatty() and not args.no_color and "NO_COLOR" not in os.environ
    if USE_COLOR and sys.platform == "win32":
        os.system("")  # turns on ANSI colours in the Windows console
    try:
        check_args(args)
        ctx = Context(args)
        summary(ctx)
        args.func(ctx)
    except (PersonError, FrequencyError, ValueError, RuntimeError, OSError) as error:
        print(f"Помилка: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nПерервано.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
