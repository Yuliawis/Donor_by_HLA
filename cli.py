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
    python cli.py hungarian --preset small --play
    python cli.py data --preset medium
    python cli.py all --preset small                   # every section one after another

Data options (--people / --preset / --generate) and settings (--method, --threshold, ...)
can be written before or after the command name.
"""

import argparse
import csv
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
    if args.max_recipients:
        recipients = recipients[: args.max_recipients]
    if args.max_donors:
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
    removed = list(args.remove or [])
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
def print_step(step, number, n_steps, recipient_labels, donor_labels):
    matrix = np.array(step["M"])
    size = len(matrix)
    assigned = set(map(tuple, step["assign"]))
    print()
    print(color(f"Крок {number}/{n_steps - 1}: {step['title']}", "1"))
    print(step["text"])
    cell = max(6, max(width(label) for label in donor_labels) + 2)
    label_size = max(width(label) for label in recipient_labels) + 2
    marks = "".join(pad("▼" if c in step["cols"] else "", cell, True) for c in range(size))
    if step["cols"]:
        print(pad("", label_size) + color(marks, "31"))
    print(pad("", label_size) + "".join(pad(label, cell, True) for label in donor_labels))
    for r in range(size):
        line = pad(recipient_labels[r], label_size)
        for c in range(size):
            value = int(matrix[r, c])
            text = f"[{value}]" if (r, c) in assigned else str(value)
            shown = pad(text, cell, True)
            if (r, c) in assigned:
                shown = color(shown, "1;32")
            elif r in step["rows"] or c in step["cols"]:
                shown = color(shown, "31")
            elif step["zeros"] and value == 0:
                shown = color(shown, "1;32")
            line += shown
        print(line + (color("  ◄", "31") if r in step["rows"] else ""))
    if step["rows"] or step["cols"]:
        print("◄ / ▼ - покриті рядки і стовпці (лінії покриття нулів).")
    if assigned:
        print("[число] - призначення.")


def cmd_hungarian(ctx):
    args = ctx.args
    title("Покрокова робота угорського алгоритму на матриці 4×4")
    n_recipients, n_donors = ctx.similarity.shape
    if not args.random and n_recipients >= 4 and n_donors >= 4:
        matrix = np.rint(np.clip(ctx.similarity[:4, :4], 0, None)).astype(int)
        if (ctx.similarity[:4, :4] < 0).any():
            print("Несумісні за кров'ю пари (-1) у демонстрації показано як 0%.")
        recipient_labels, donor_labels = ctx.recipient_ids[:4], ctx.donor_ids[:4]
        print("Матриця: перші 4×4 з поточних даних.")
    else:
        if not args.random:
            print("У поточних даних менше 4 реципієнтів або донорів, тому показана випадкова матриця.")
        matrix = np.random.default_rng(args.demo_seed).integers(20, 101, (4, 4))
        recipient_labels, donor_labels = [f"R{i + 1}" for i in range(4)], [f"D{i + 1}" for i in range(4)]
        print(f"Випадкова матриця (seed {args.demo_seed}).")
    steps = backend.hungarian_steps(matrix)
    if args.step is not None:
        if not 0 <= args.step < len(steps):
            raise ValueError(f"--step має бути від 0 до {len(steps) - 1}")
        print_step(steps[args.step], args.step, len(steps), recipient_labels, donor_labels)
        return
    for number, step in enumerate(steps):
        print_step(step, number, len(steps), recipient_labels, donor_labels)
        if args.play and number < len(steps) - 1:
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
    data.add_argument("--missing-rate", type=float, default=d(0.0), help="ймовірність відсутнього локуса, 0..0.5")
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

    sub = add("hungarian", "покрокова демонстрація угорського алгоритму на матриці 4×4", cmd_hungarian)
    sub.add_argument("--random", action="store_true", help="випадкова матриця замість перших 4×4 з даних")
    sub.add_argument("--demo-seed", type=int, default=7, help="seed випадкової матриці (7)")
    sub.add_argument("--step", type=int, metavar="N", help="показати лише крок N")
    sub.add_argument("--play", action="store_true", help="показувати кроки з паузою (автоплей)")
    sub.add_argument("--delay", type=float, default=1.4, help="пауза між кроками для --play, с (1.4)")

    add("data", "огляд даних: групи крові, сумісність, відсутні локуси", cmd_data)

    sub = add("all", "усі розділи поспіль (results, heatmap, unmatched, murty, compare, data)", cmd_all)
    sub.set_defaults(rows=20, cols=12, row_start=0, col_start=0, recipient=None, diff=None, repeat=3, csv=None)
    return parser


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
        if not 0 <= args.threshold <= 100:
            raise ValueError("--threshold має бути від 0 до 100")
        if args.k < 1 or args.backups < 0:
            raise ValueError("-k має бути >= 1, --backups >= 0")
        ctx = Context(args)
        summary(ctx)
        args.func(ctx)
    except (PersonError, FrequencyError, ValueError, RuntimeError, OSError) as error:
        print(f"Помилка: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
