import unittest

from scripts.make_task2_ablation_banks_v2 import parse_int_list


class ParseIntListTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_int_list("1,4,8,16"), [1, 4, 8, 16])

    def test_rejects_duplicates_and_nonpositive_values(self):
        for value in ("1,1", "0,1", ""):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_int_list(value)


if __name__ == "__main__":
    unittest.main()
