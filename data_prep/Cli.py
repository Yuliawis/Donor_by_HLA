"""Командний рядок для всього пайплайну: файл -> матриця схожості -> пари.

Запускати з кореня репозиторію (там, де лежать папки matching/ і scoring/):

    # створити готовий набір (small, medium або large)
    python -m data_prep.cli generate --preset small

    # або набір із власними параметрами
    python -m data_prep.cli generate --recipients 10 --donors 15 --seed 5 --out my.json

    # підібрати пари (id на R це реципієнти, id на D це донори)
    python -m data_prep.cli match --people data_prep/datasets/small.json --threshold 30
"""

import argparse
import csv
import sys
from pathlib import Path

from data_prep.generator import PRESETS, FrequencyError, generate_people
from data_prep.person import PersonError, load_people, save_people

DATASETS_FOLDER = Path(__file__).parent / "datasets"


def make_parser():
    parser = argparse.ArgumentParser(description="Підбір донорів за HLA: файл -> матриця -> пари")
    commands = parser.add_subparsers(dest="command", required=True)

    # --- generate ---
    gen = commands.add_parser("generate", help="створити синтетичний набір людей")
    gen.add_argument("--preset", choices=list(PRESETS), help="готовий набір: small, medium або large")
    gen.add_argument("--recipients", type=int, default=5, help="скільки реципієнтів")
    gen.add_argument("--donors", type=int, default=8, help="скільки донорів")
    gen.add_argument("--seed", type=int, default=1, help="seed (однаковий seed дає однакові дані)")
    gen.add_argument("--missing-rate", type=float, default=0.0, help="ймовірність відсутнього локуса, 0..1")
    gen.add_argument("--out", help="куди зберегти файл")

    # --- match ---
    match = commands.add_parser("match", help="підібрати пари реципієнт-донор")
    match.add_argument("--people", required=True, help="JSON-файл, де R... це реципієнти, а D... донори")
    match.add_argument("--algorithm", choices=["hungarian", "auction", "greedy"], default="hungarian")
    match.add_argument("--threshold", type=float, default=50, help="мінімальна схожість у %% (за замовчуванням 50)")
    match.add_argument("--no-blood-check", action="store_true", help="не перевіряти групу крові")
    match.add_argument("--out", help="зберегти результат у CSV-файл")
    return parser


def run_generate(args):
    if args.preset:
        n_recipients, n_donors, seed = PRESETS[args.preset]
        out = args.out or DATASETS_FOLDER / f"{args.preset}.json"
    else:
        n_recipients, n_donors, seed = args.recipients, args.donors, args.seed
        if not args.out:
            raise ValueError("без --preset потрібно вказати --out")
        out = args.out

    people = generate_people(n_recipients, n_donors, seed, missing_rate=args.missing_rate)
    save_people(people, out)
    print(f"Збережено {out}: {n_recipients} реципієнтів і {n_donors} донорів (seed {seed})")


def run_match(args):
    # Імпортуємо тут, щоб generate працював і без папок matching/ та scoring/
    from scoring.similarity import mismatches, similarity_matrix

    if args.algorithm == "hungarian":
        from matching.hungarian_algorithm import solve
    elif args.algorithm == "auction":
        from matching.auction_algorithm import solve
    else:
        from matching.greedy import solve

    # 1. Файл: ділимо людей на реципієнтів і донорів за першою літерою id
    people = load_people(args.people)
    recipients = [p for p in people if p.id.startswith("R")]
    donors = [p for p in people if p.id.startswith("D")]
    if len(recipients) + len(donors) != len(people):
        raise ValueError("id кожної людини має починатися з R (реципієнт) або D (донор)")
    if not recipients or not donors:
        raise ValueError("потрібен хоча б один реципієнт і один донор")
    if len(recipients) > len(donors):
        raise ValueError("реципієнтів не може бути більше, ніж донорів")

    # 2. Матриця схожості (рядки це реципієнти, стовпчики це донори)
    r_dicts = [p.to_dict() for p in recipients]
    d_dicts = [p.to_dict() for p in donors]
    matrix = similarity_matrix(r_dicts, d_dicts, check_blood=not args.no_blood_check)
    print(f"Матриця схожості: {len(recipients)} реципієнтів x {len(donors)} донорів")

    # 3. Пари
    result = solve(matrix, args.threshold)
    rows = []
    for i, recipient in enumerate(recipients):
        j = result["pairs"][i]   # номер донора або None
        if j is None:
            rows.append([recipient.id, "-", "-", "-"])
        else:
            rows.append([recipient.id, donors[j].id, f"{result['scores'][i]:.1f}", mismatches(r_dicts[i], d_dicts[j])])

    print(f"Алгоритм: {args.algorithm}, поріг: {args.threshold}%\n")
    print(f"{'реципієнт':<11}{'донор':<8}{'схожість':<10}A-B-DR")
    for row in rows:
        print(f"{row[0]:<11}{row[1]:<8}{row[2]:<10}{row[3]}")
    print(f"\nПідібрано пар: {result['n_matched']} з {len(recipients)}")

    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["recipient", "donor", "similarity", "mismatches"])
            writer.writerows(rows)
        print(f"Результат збережено: {args.out}")


def main(argv=None):
    args = make_parser().parse_args(argv)
    try:
        if args.command == "generate":
            run_generate(args)
        else:
            run_match(args)
    except (PersonError, FrequencyError, ValueError, OSError) as error:
        print(f"Помилка: {error}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
