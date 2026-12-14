"""Тести парсера HLA та моделі людини.
Запуск з кореня репозиторію:
    python -m unittest discover -s data_prep/tests -t .
"""
import unittest
from data_prep.hla_parser import HLAParseError, is_valid_allele, normalize_allele, parse_allele
from data_prep.person import Person, PersonError


class ParserTest(unittest.TestCase):
    def test_from_one_to_four_fields(self):
        self.assertEqual(parse_allele("A*02"), ("A", ["02"], ""))
        self.assertEqual(parse_allele("A*02:01"), ("A", ["02", "01"], ""))
        self.assertEqual(parse_allele("B*15:01:01"), ("B", ["15", "01", "01"], ""))
        self.assertEqual(parse_allele("DRB1*03:01:01:02"), ("DRB1", ["03", "01", "01", "02"], ""))

    def test_all_loci(self):
        for text in ["A*02:01", "B*07:02", "C*07:01", "DRB1*15:01", "DQB1*06:02"]:
            self.assertTrue(is_valid_allele(text), text)

    def test_suffix(self):
        self.assertEqual(parse_allele("A*01:01:01:02N"), ("A", ["01", "01", "01", "02"], "N"))
        self.assertEqual(parse_allele("A*02N"), ("A", ["02"], "N"))

    def test_spaces_and_case_are_fixed(self):
        self.assertEqual(normalize_allele("  a*02:01 "), "A*02:01")
        self.assertEqual(normalize_allele("drb1*15:01"), "DRB1*15:01")



    def test_wrong_alleles_have_clear_messages(self):
        # (неправильна алель, що має бути у повідомленні)
        cases = [
            ("", "порожній"),
            ("   ", "порожній"),
            ("A02:01", "'*'"),
            ("A*02*01", "'*'"),
            ("Z*01:01", "невідомий локус"),
            ("*02:01", "невідомий локус"),
            ("A*", "немає жодного поля"),
            ("A*02:", "порожнє"),
            ("A*:01", "порожнє"),
            ("A*02::01", "порожнє"),
            ("A*ab:01", "лише з цифр"),
            ("A*02:0x", "лише з цифр"),
            ("A*2:01", "від 2 до 4 цифр"),
            ("A*02:12345", "від 2 до 4 цифр"),
            ("A*01:01:01:01:01", "забагато полів"),
            ("A*02N:01", "лише з цифр"),   # суфікс може бути тільки в кінці
            ("A*02:01X", "лише з цифр"),   # X не є суфіксом
            ("A *02:01", "невідомий локус"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                with self.assertRaises(HLAParseError) as context:
                    parse_allele(text)
                self.assertIn(expected, str(context.exception))

    def test_not_a_string(self):
        for value in [None, 5, ["A*02:01"]]:
            with self.subTest(value=value):
                with self.assertRaises(HLAParseError):
                    parse_allele(value)

    def test_is_valid_allele(self):
        self.assertTrue(is_valid_allele("A*02:01"))
        self.assertFalse(is_valid_allele("A*ab:01"))


class PersonTest(unittest.TestCase):
    HLA = {
        "A": ["A*02:01", "A*24:02"],
        "B": ["B*07:02", "B*07:02"],      # гомозигота
        "DRB1": ["DRB1*15:01", "DRB1*04:01"],
    }

    def test_person_data(self):
        person = Person("R1", "A", self.HLA)
        self.assertEqual(person.alleles("A"), ["A*02:01", "A*24:02"])
        self.assertTrue(person.is_homozygous("B"))
        self.assertFalse(person.is_homozygous("A"))

    def test_missing_loci(self):
        person = Person("R1", "A", self.HLA)
        self.assertEqual(person.missing_loci(), ["C", "DQB1"])
        self.assertEqual(person.alleles("C"), [])
        self.assertFalse(person.is_homozygous("C"))
        # None і порожній список теж означають "локуса немає"
        person = Person("R2", "O", {"A": None, "B": [], "C": ["C*07:01", "C*07:02"]})
        self.assertEqual(person.missing_loci(), ["A", "B", "DRB1", "DQB1"])

    def test_one_allele_means_homozygous(self):
        person = Person("R1", "O", {"A": ["A*02:01"]})
        self.assertEqual(person.alleles("A"), ["A*02:01", "A*02:01"])

    def test_blood_type(self):
        for good in ["O", "A", "B", "AB", None]:
            self.assertEqual(Person("R1", good).blood_type, good)
        for bad in ["C", "A+", "O-", "a", "ab", "", "0"]:
            with self.subTest(blood=bad):
                with self.assertRaises(PersonError):
                    Person("R1", bad)

    def test_bad_hla(self):
        cases = [
            {"A": ["A*02:01", "A*24:02", "A*01:01"]},   # три алелі
            {"A": ["B*07:02", "A*02:01"]},              # алель не з того локуса
            {"A": ["A*zz:01", "A*02:01"]},              # погана алель
            {"X": ["A*02:01"]},                         # невідомий локус
            "рядок замість словника",
        ]
        for hla in cases:
            with self.subTest(hla=hla):
                with self.assertRaises(PersonError):
                    Person("R1", "A", hla)

    def test_bad_id(self):
        for bad in ["", "   ", None, 5]:
            with self.subTest(id=bad):
                with self.assertRaises(PersonError):
                    Person(bad, "A")

    def test_error_names_the_person(self):
        with self.assertRaises(PersonError) as context:
            Person("R7", "X")
        self.assertIn("R7", str(context.exception))

    def test_to_dict_and_back(self):
        person = Person("R1", "A", self.HLA)
        data = person.to_dict()
        self.assertEqual(list(data), ["id", "blood_type", "hla"])
        self.assertNotIn("C", data["hla"])
        self.assertEqual(Person.from_dict(data).to_dict(), data)

    def test_old_format_without_hla_key(self):
        person = Person.from_dict({"id": "R1", "blood_type": "A", **self.HLA})
        self.assertEqual(person.to_dict(), Person("R1", "A", self.HLA).to_dict())

if __name__ == "__main__":
    unittest.main()
