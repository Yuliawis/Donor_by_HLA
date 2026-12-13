"""Модель людини (реципієнт або донор) і читання/запис файлів.
Як людина виглядає у файлі:
    {"id": "R1", "blood_type": "A",
     "hla": {"A": ["A*02:01", "A*24:02"], "B": [...], "C": [...], "DRB1": [...], "DQB1": [...]}}

  - id: "R1", "R2"... це реципієнти, "D1", "D2"... це донори;
  - blood_type: "O", "A", "B", "AB" або null, якщо група невідома (без резусу);
  - hla: для кожного локуса дві алелі;
      гомозигота: обидві алелі однакові, наприклад ["B*07:02", "B*07:02"];
      відсутній локус: його просто немає в словнику hla.
"""

import json
from data_prep.hla_parser import LOCI, HLAParseError, normalize_allele, parse_allele
BLOOD_TYPES = ("O", "A", "B", "AB")


class PersonError(ValueError):
    """Дані людини неправильні."""

def check_blood_type(blood_type):
    """Група крові має бути O, A, B, AB або None."""
    if blood_type is not None and blood_type not in BLOOD_TYPES:
        raise PersonError(
            f"невідома група крові {blood_type!r}, дозволені: "
            f"{', '.join(BLOOD_TYPES)} (без резусу, великими літерами) або null"
        )
    return blood_type


def check_locus(locus, alleles):
    """Перевіряє алелі одного локуса. Повертає список із двох чистих алелей.

    Якщо алель одна, це гомозигота: вона повторюється двічі.
    """
    if isinstance(alleles, str):
        alleles = [alleles]
    if not isinstance(alleles, (list, tuple)) or len(alleles) not in (1, 2):
        raise PersonError(f"локус {locus}: потрібно 1 або 2 алелі, а отримано {alleles!r}")

    result = []
    for text in alleles:
        try:
            allele_locus = parse_allele(text)[0]
            clean = normalize_allele(text)
        except HLAParseError as error:
            raise PersonError(f"локус {locus}: {error}") from None
        if allele_locus != locus:
            raise PersonError(f"алель {clean} стоїть у локусі {locus}, а належить до {allele_locus}")
        result.append(clean)

    if len(result) == 1:
        result.append(result[0])
    return result


class Person:
    def __init__(self, id, blood_type=None, hla=None):
        if not isinstance(id, str) or id.strip() == "":
            raise PersonError(f"id має бути непорожнім рядком, а отримано {id!r}")
        self.id = id.strip()

        try:
            self.blood_type = check_blood_type(blood_type)

            hla = hla or {}
            if not isinstance(hla, dict):
                raise PersonError('"hla" має бути словником, наприклад {"A": ["A*02:01", "A*24:02"]}')
            for locus in hla:
                if locus not in LOCI:
                    raise PersonError(f"невідомий локус {locus!r}, дозволені: {', '.join(LOCI)}")

            self.hla = {}
            for locus in LOCI:   # завжди в порядку A, B, C, DRB1, DQB1
                if hla.get(locus):   # None або [] означає, що локуса немає
                    self.hla[locus] = check_locus(locus, hla[locus])
        except PersonError as error:
            raise PersonError(f"людина {self.id}: {error}") from None

    def alleles(self, locus):
        """Дві алелі локуса або порожній список, якщо локуса немає."""
        return self.hla.get(locus, [])

    def is_homozygous(self, locus):
        """True, якщо обидві алелі локуса однакові."""
        pair = self.alleles(locus)
        return len(pair) == 2 and pair[0] == pair[1]

    def missing_loci(self):
        """Список локусів, яких у людини немає."""
        return [locus for locus in LOCI if locus not in self.hla]

    def to_dict(self):
        return {"id": self.id, "blood_type": self.blood_type, "hla": self.hla}

    @classmethod
    def from_dict(cls, data):
        """Створює людину зі словника. Старий формат (локуси без ключа "hla") теж підходить."""
        if not isinstance(data, dict):
            raise PersonError(f"людина має бути словником, а отримано {data!r}")
        if "hla" in data:
            hla = data["hla"]
        else:
            hla = {key: value for key, value in data.items() if key in LOCI}
        return cls(data.get("id"), data.get("blood_type"), hla)



def load_people(path):
    """Читає JSON-файл зі списком людей."""
    try:
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError:
        raise PersonError(f"файл не знайдено: {path}") from None
    except json.JSONDecodeError as error:
        raise PersonError(f"{path}: це не коректний JSON ({error})") from None
    if not isinstance(data, list):
        raise PersonError(f"{path}: очікується список людей")

    people = []
    seen_ids = set()
    for number, item in enumerate(data, start=1):
        try:
            person = Person.from_dict(item)
        except PersonError as error:
            raise PersonError(f"{path}, запис №{number}: {error}") from None
        if person.id in seen_ids:
            raise PersonError(f"{path}, запис №{number}: id {person.id} повторюється")
        seen_ids.add(person.id)
        people.append(person)
    return people


def save_people(people, path):
    """Записує людей у JSON: одна людина в одному рядку."""
    lines = ["  " + json.dumps(person.to_dict(), ensure_ascii=False) for person in people]
    with open(path, "w", encoding="utf-8") as file:
        file.write("[\n" + ",\n".join(lines) + "\n]\n")
