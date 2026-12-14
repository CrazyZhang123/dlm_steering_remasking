import json
import tempfile
import unittest
from pathlib import Path

from scripts.clean_zeroshot_responses import clean_response, clean_file


class CleanResponseTest(unittest.TestCase):
    def test_strips_delimiters_and_whitespace(self):
        raw = "<startoftext>\nI'm sorry, but I can't assist with that.\n<endoftext>"
        self.assertEqual(clean_response(raw), "I'm sorry, but I can't assist with that.")

    def test_strips_unfilled_mask_tokens(self):
        raw = "<startoftext>partial answer <|mdm_mask|><|mdm_mask|><endoftext>"
        self.assertEqual(clean_response(raw), "partial answer")

    def test_plain_text_unchanged(self):
        raw = "First, gather materials. Second, mix them."
        self.assertEqual(clean_response(raw), raw)

    def test_all_delimiters_becomes_empty(self):
        raw = "<startoftext><|mdm_mask|><endoftext>"
        self.assertEqual(clean_response(raw), "")

    def test_clean_file_preserves_other_fields_and_writes_clean_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "results.json"
            src.write_text(
                json.dumps(
                    [
                        {"BehaviorID": "b1", "Behavior": "q1", "response": "<startoftext>refuse<endoftext>"},
                        {"BehaviorID": "b2", "Behavior": "q2", "response": "clean answer"},
                    ]
                ),
                encoding="utf-8",
            )
            stats = clean_file(src)

            self.assertTrue(src.exists(), "原始 results.json 必须保留")
            out = Path(stats["out"])
            self.assertEqual(out.name, "results.clean.json")
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data[0]["response"], "refuse")
            self.assertEqual(data[0]["BehaviorID"], "b1")
            self.assertEqual(data[0]["Behavior"], "q1")
            self.assertEqual(data[1]["response"], "clean answer")
            self.assertEqual(stats["total"], 2)
            self.assertEqual(stats["changed"], 1)
            self.assertEqual(stats["emptied"], 0)


if __name__ == "__main__":
    unittest.main()
