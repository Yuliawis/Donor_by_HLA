"""Тести генератора синтетичних даних.
Запуск з кореня репозиторію:
    python -m unittest discover -s data_prep/tests -t .
"""

import os
import tempfile
import unittest
from pathlib import Path

from data_prep.generator import (
    BLOOD_FREQ,
    PRESETS,
    FrequencyError,
    generate_people,
    load_frequencies,
)
from data_prep.hla_parser import LOCI
from data_prep.person import BLOOD_TYPES, load_people, save_people

DATASETS = Path(__file__).resolve().parents[1] / "datasets"

def as_dicts(people):
    """Список людей у вигляді словників (щоб легко порівнювати)."""
    return [person.to_dict() for person in people]


class GeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.freq = load_frequencies()   # справжні файли з папки frequencies/

    def test_same_seed_gives_same_people(self):
        first = generate_people(20, 30, seed=42, frequencies=self.freq)
        second = generate_people(20, 30, seed=42, frequencies=self.freq)
        self.assertEqual(as_dicts(first), as_dicts(second))

    def test_different_seed_gives_different_people(self):
        first = generate_people(20, 30, seed=1, frequencies=self.freq)
        second = generate_people(20, 30, seed=2, frequencies=self.freq)
        self.assertNotEqual(as_dicts(first), as_dicts(second))

    def test_counts_and_ids(self):
        people = generate_people(3, 2, seed=1, frequencies=self.freq)
        self.assertEqual([p.id for p in people], ["R1", "R2", "R3", "D1", "D2"])
        self.assertEqual(generate_people(0, 0, seed=1, frequencies=self.freq), [])

    def test_every_person_is_complete(self):
        for person in generate_people(50, 50, seed=3, frequencies=self.freq):
            self.assertIn(person.blood_type, BLOOD_TYPES)
            self.assertEqual(person.missing_loci(), [])
            for locus in LOCI:
                self.assertEqual(len(person.alleles(locus)), 2)
                for allele in person.alleles(locus):
                    self.assertIn(allele, self.freq[locus][0])   # алель є в таблиці частот

    def test_blood_groups_are_close_to_target(self):
        people = generate_people(3000, 0, seed=5, frequencies=self.freq)
        for blood_type, share in BLOOD_FREQ.items():
            real_share = sum(p.blood_type == blood_type for p in people) / len(people)
            self.assertAlmostEqual(real_share, share, delta=0.03)

    def test_common_allele_is_common(self):
        people = generate_people(3000, 0, seed=6, frequencies=self.freq)
        alleles, weights = self.freq["DRB1"]
        top = alleles[weights.index(max(weights))]   # найчастіша алель у таблиці
        all_drb1 = [a for p in people for a in p.alleles("DRB1")]
        real_share = all_drb1.count(top) / len(all_drb1)
        self.assertAlmostEqual(real_share, max(weights), delta=0.03)

    def test_homozygotes_appear(self):
        people = generate_people(500, 0, seed=7, frequencies=self.freq)
        self.assertTrue(any(p.is_homozygous("DQB1") for p in people))
        self.assertTrue(any(not p.is_homozygous("DQB1") for p in people))

    def test_missing_loci(self):
        people = generate_people(300, 0, seed=8, frequencies=self.freq, missing_rate=0.4)
        self.assertTrue(any(p.missing_loci() for p in people))
        self.assertTrue(any(not p.missing_loci() for p in people))
        everything_lost = generate_people(5, 0, seed=8, frequencies=self.freq, missing_rate=1)
        self.assertTrue(all(p.hla == {} for p in everything_lost))

    def test_bad_arguments(self):
        for kwargs in [{"n_recipients": -1, "n_donors": 0},
                       {"n_recipients": 1, "n_donors": -1},
                       {"n_recipients": 1, "n_donors": 1, "missing_rate": 2}]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    generate_people(seed=1, frequencies=self.freq, **kwargs)

    def test_save_and_load(self):
        people = generate_people(5, 5, seed=9, frequencies=self.freq, missing_rate=0.3)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "people.json")
            save_people(people, path)
            self.assertEqual(as_dicts(load_people(path)), as_dicts(people))


class FrequencyFilesTest(unittest.TestCase):
    def write_files(self, folder, **changes):
        """Створює правильні файли частот; changes замінює вміст окремих файлів."""
        for locus in LOCI:
            text = changes.get(locus, f"allele,frequency\n{locus}*01:01,0.6\n{locus}*02:01,0.4\n")
            with open(os.path.join(folder, f"{locus}.csv"), "w", encoding="utf-8") as file:
                file.write(text)

    def test_real_files_are_valid(self):
        freq = load_frequencies()
        self.assertEqual(list(freq), list(LOCI))
        for locus, (alleles, weights) in freq.items():
            self.assertEqual(len(alleles), len(weights))
            self.assertAlmostEqual(sum(weights), 1, delta=0.02)

    def test_good_custom_files(self):
        with tempfile.TemporaryDirectory() as folder:
            self.write_files(folder)
            self.assertEqual(load_frequencies(folder)["A"], (["A*01:01", "A*02:01"], [0.6, 0.4]))

    def test_bad_files(self):
        header = "allele,frequency\n"
        cases = [
            ("A*zz:01,1\n", "лише з цифр"),         # погана алель
            ("A*01:01,abc\n", "could not convert"),  # частота не число
            ("A*01:01,-1\n", "більшою за 0"),
            ("A*01:01,0.5\nA*01:01,0.5\n", "повторюється"),
            ("B*07:02,1\n", "не з локуса A"),
        ]
        for rows, expected in cases:
            with self.subTest(rows=rows):
                with tempfile.TemporaryDirectory() as folder:
                    self.write_files(folder, A=header + rows)
                    with self.assertRaises(FrequencyError) as context:
                        load_frequencies(folder)
                    self.assertIn(expected, str(context.exception))

    def test_wrong_header_and_missing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            self.write_files(folder, A="name,value\nA*01:01,1\n")
            with self.assertRaises(FrequencyError):
                load_frequencies(folder)
            self.write_files(folder)
            os.remove(os.path.join(folder, "C.csv"))
            with self.assertRaises(FrequencyError):
                load_frequencies(folder)


class ReadyDatasetsTest(unittest.TestCase):
    def test_files_are_what_the_generator_gives(self):
        """datasets/small.json, medium.json, large.json мають збігатися з результатом генератора."""
        for name, (n_recipients, n_donors, seed) in PRESETS.items():
            with self.subTest(name=name):
                expected = generate_people(n_recipients, n_donors, seed)
                real = load_people(DATASETS / f"{name}.json")
                self.assertEqual(as_dicts(real), as_dicts(expected))

    def test_small_is_5_by_8_and_large_is_up_to_2000(self):
        small = load_people(DATASETS / "small.json")
        self.assertEqual(sum(p.id.startswith("R") for p in small), 5)
        self.assertEqual(sum(p.id.startswith("D") for p in small), 8)
        self.assertLessEqual(len(load_people(DATASETS / "large.json")), 2000)

if __name__ == "__main__":
    unittest.main()
