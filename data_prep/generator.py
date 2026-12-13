"""Генератор синтетичних реципієнтів і донорів.
  - алелі обираються за частотами з AFND (папка frequencies/, популяція England North West);
  - група крові за розподілом NHS Blood and Transplant;
  - однаковий seed завжди дає однакових людей.

Спрощення: локуси обираються незалежно один від одного (гаплотипи не враховано).
"""

import csv
import random
from pathlib import Path
from data_prep.hla_parser import LOCI, HLAParseError, normalize_allele
from data_prep.person import Person

FREQ_FOLDER = Path(__file__).parent / "frequencies"

# Частки груп крові (NHS Blood and Transplant, донори, лютий 2026, резус не враховано)
BLOOD_FREQ = {"O": 0.50, "A": 0.36, "B": 0.11, "AB": 0.03}

# Три готові набори: (скільки реципієнтів, скільки донорів, seed)
PRESETS = {
    "small": (5, 8, 1),
    "medium": (100, 160, 2),
    "large": (750, 1200, 3),
}


class FrequencyError(ValueError):
    """Файл із частотами неправильний."""

def load_frequencies(folder=FREQ_FOLDER):
    """Читає A.csv, B.csv, C.csv, DRB1.csv, DQB1.csv (колонки allele,frequency).
    Повертає словник: локус -> (список алелей, список частот).
    """
    result = {}
    for locus in LOCI:
        path = Path(folder) / f"{locus}.csv"
        if not path.exists():
            raise FrequencyError(f"немає файлу з частотами: {path}")

        alleles = []
        weights = []
        with open(path, newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != ["allele", "frequency"]:
                raise FrequencyError(f"{path}: у першому рядку має бути allele,frequency")
            for line, row in enumerate(reader, start=2):
                try:
                    allele = normalize_allele(row["allele"])
                    weight = float(row["frequency"])
                except (HLAParseError, ValueError, TypeError) as error:
                    raise FrequencyError(f"{path}, рядок {line}: {error}") from None
                if not allele.startswith(locus + "*"):
                    raise FrequencyError(f"{path}, рядок {line}: алель {allele} не з локуса {locus}")
                if weight <= 0:
                    raise FrequencyError(f"{path}, рядок {line}: частота має бути більшою за 0")
                if allele in alleles:
                    raise FrequencyError(f"{path}, рядок {line}: алель {allele} повторюється")
                alleles.append(allele)
                weights.append(weight)
        result[locus] = (alleles, weights)
    return result


def make_person(rng, person_id, frequencies, missing_rate=0.0):
    """Створює одну випадкову людину.

    missing_rate це ймовірність (від 0 до 1), що локус буде відсутній.
    """
    hla = {}
    for locus in LOCI:
        alleles, weights = frequencies[locus]
        pair = rng.choices(alleles, weights=weights, k=2)   # дві алелі за частотами
        if missing_rate > 0 and rng.random() < missing_rate:
            continue   # цей локус "втрачено"
        hla[locus] = pair

    blood_type = rng.choices(list(BLOOD_FREQ), weights=list(BLOOD_FREQ.values()), k=1)[0]
    return Person(person_id, blood_type, hla)


def generate_people(n_recipients, n_donors, seed, frequencies=None, missing_rate=0.0):
    """Спочатку реципієнти R1, R2, ..., потім донори D1, D2, ..."""
    if n_recipients < 0 or n_donors < 0:
        raise ValueError("кількість людей не може бути від'ємною")
    if not 0 <= missing_rate <= 1:
        raise ValueError("missing_rate має бути від 0 до 1")
    if frequencies is None:
        frequencies = load_frequencies()

    rng = random.Random(seed)   # власний генератор випадкових чисел із seed
    people = []
    for number in range(1, n_recipients + 1):
        people.append(make_person(rng, f"R{number}", frequencies, missing_rate))
    for number in range(1, n_donors + 1):
        people.append(make_person(rng, f"D{number}", frequencies, missing_rate))
    return people
