import unittest

from preprocessing import preprocess


class PreprocessTests(unittest.TestCase):
    def test_preserves_order_and_repetitions(self):
        self.assertEqual(preprocess("The CAT, cat! And dogs"), ["cat", "cat", "dogs"])

    def test_separates_words_and_keeps_numbers(self):
        self.assertEqual(
            preprocess("AI-powered\t5G/2026—News_42"),
            ["ai", "powered", "5g", "2026", "news", "42"],
        )

    def test_removes_only_whole_stopwords(self):
        self.assertEqual(preprocess("In India, the theme is NOT new"), [
            "india", "theme", "not", "new",
        ])

    def test_no_tokens(self):
        for text in ("", " \n\t", "?!...", "A, an, THE"):
            with self.subTest(text=text):
                self.assertEqual(preprocess(text), [])

    def test_missing_text_is_not_a_word(self):
        with self.assertRaises(TypeError):
            preprocess(None)
