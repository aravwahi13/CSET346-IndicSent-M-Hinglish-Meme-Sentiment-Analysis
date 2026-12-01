"""Small checks for data cleaning and the Hinglish heuristic."""

import unittest

import pandas as pd

from src.data import clean_text, detect_script, likely_hinglish, make_splits


class DataTests(unittest.TestCase):
    def test_clean_text_removes_urls_and_keeps_emoji(self):
        self.assertEqual(clean_text("  Bahut acha https://example.com  😀 "), "Bahut acha 😀")

    def test_script_detection(self):
        self.assertEqual(detect_script("यह ठीक है"), "Devanagari")
        self.assertEqual(detect_script("yeh theek hai"), "Roman")

    def test_hinglish_flag(self):
        self.assertTrue(likely_hinglish("yeh meme bahut acha hai"))
        self.assertFalse(likely_hinglish("this caption is only English"))

    def test_split_sizes(self):
        labels = ["Positive"] * 40 + ["Neutral"] * 40 + ["Negative"] * 40
        frame = pd.DataFrame({"label": labels, "text": ["x"] * 120})
        train, validation, test = make_splits(frame)
        self.assertEqual((len(train), len(validation), len(test)), (84, 18, 18))


if __name__ == "__main__":
    unittest.main()
