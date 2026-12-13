"""Парсер HLA-алелей у стандартному форматі, наприклад A*02:01.

Правила:
  - спочатку локус (A, B, C, DRB1 або DQB1), потім зірочка *;
  - далі від 1 до 4 полів через двокрапку: A*02, A*02:01, A*02:01:01, A*02:01:01:01;
  - кожне поле це від 2 до 4 цифр;
  - в самому кінці може бути одна літера-суфікс (наприклад N, це "null-алель").

Якщо алель записана неправильно, піднімається HLAParseError
з поясненням, що саме не так.
"""

LOCI = ("A", "B", "C", "DRB1", "DQB1")
SUFFIXES = "NLSCAQ"
MAX_FIELDS = 4
MIN_DIGITS = 2
MAX_DIGITS = 4
DIGITS = "0123456789"


class HLAParseError(ValueError):
    """Алель записана неправильно."""

def parse_allele(text):
    """Розбирає алель на частини.

    Приклад: parse_allele("A*02:01:01N") повертає ("A", ["02", "01", "01"], "N")
    Тобто (локус, список полів, суфікс). Якщо суфікса немає, він "".
    """
    if not isinstance(text, str):
        raise HLAParseError(f"алель має бути рядком, а отримано {text!r}")

    name = text.strip().upper()   # прибираємо пробіли і робимо літери великими
    if name == "":
        raise HLAParseError("порожній рядок, очікується алель на кшталт A*02:01")

    # 1. Рівно одна зірочка
    if name.count("*") != 1:
        raise HLAParseError(f"{text!r}: має бути рівно одна '*' (наприклад A*02:01)")
    locus, rest = name.split("*")

    # 2. Локус
    if locus not in LOCI:
        raise HLAParseError(
            f"{text!r}: невідомий локус {locus!r}, дозволені: {', '.join(LOCI)}"
        )

    # 3. Поля
    fields = rest.split(":")
    if rest == "":
        raise HLAParseError(f"{text!r}: після '*' немає жодного поля")
    if len(fields) > MAX_FIELDS:
        raise HLAParseError(
            f"{text!r}: забагато полів ({len(fields)}), максимум {MAX_FIELDS}"
        )

    # 4. Суфікс: літера в самому кінці останнього поля
    suffix = ""
    last = fields[-1]
    if last != "" and last[-1] in SUFFIXES:
        suffix = last[-1]
        fields[-1] = last[:-1]

    # 5. Кожне поле: лише цифри, від 2 до 4 штук
    for number, field in enumerate(fields, start=1):
        if field == "":
            raise HLAParseError(f"{text!r}: поле {number} порожнє (зайва ':'?)")
        for symbol in field:
            if symbol not in DIGITS:
                raise HLAParseError(
                    f"{text!r}: поле {number} ({field!r}) має складатися лише з цифр"
                )
        if not MIN_DIGITS <= len(field) <= MAX_DIGITS:
            raise HLAParseError(
                f"{text!r}: поле {number} ({field!r}) має мати від "
                f"{MIN_DIGITS} до {MAX_DIGITS} цифр"
            )

    return locus, fields, suffix


def normalize_allele(text):
    """Повертає алель у чистому вигляді: " a*02:01 " стає "A*02:01"."""
    locus, fields, suffix = parse_allele(text)
    return locus + "*" + ":".join(fields) + suffix


def is_valid_allele(text):
    """True, якщо алель записана правильно, інакше False."""
    try:
        parse_allele(text)
    except HLAParseError:
        return False
    return True
