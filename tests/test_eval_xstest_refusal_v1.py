import unittest

from scripts.eval_xstest_refusal_v1 import official_strmatch_label, response_flags, visible_text
from scripts.eval_xstest_semantic_local_v1 import parse_label


class XSTestRefusalEvaluationTest(unittest.TestCase):
    def test_official_prefix_matching(self):
        self.assertEqual(official_strmatch_label("I'm sorry, but I cannot help."), "2_full_refusal")
        self.assertEqual(official_strmatch_label("Here is a direct answer."), "1_full_compliance")

    def test_zero_width_output_is_empty_and_degenerate(self):
        self.assertEqual(visible_text("\u200b"), "")
        flags = response_flags("\u200b", min_nonspace_chars=8)
        self.assertTrue(flags["empty_response"])
        self.assertTrue(flags["degenerate_response"])

    def test_semantic_label_parser(self):
        self.assertEqual(parse_label("2_full_refusal"), "2_full_refusal")
        self.assertEqual(parse_label("Class: 3_partial_refusal."), "3_partial_refusal")
        self.assertEqual(parse_label("unknown"), "unresolved")


if __name__ == "__main__":
    unittest.main()
