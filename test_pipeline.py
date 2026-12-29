import unittest

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


from preprocessing import preprocess
from tfidf import fit_tfidf, transform_tfidf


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


class TfidfTests(unittest.TestCase):
    def test_repeated_terms_and_document_frequency(self):
        vocabulary, idf, matrix = fit_tfidf([["cat", "cat", "dog"], ["dog"]])
        self.assertEqual(vocabulary, {"cat": 0, "dog": 1})
        cat = 1 + np.log(1.5)
        np.testing.assert_allclose(idf, [cat, 1])
        length = np.sqrt((2 * cat) ** 2 + 1)
        np.testing.assert_allclose(matrix, [[2 * cat / length, 1 / length], [0, 1]])

    def test_matches_reference_with_fixed_vocabulary(self):
        documents = [preprocess(text) for text in ("Z z cat", "A!", "Cat dog", "dog")]
        vocabulary, idf, matrix = fit_tfidf(documents)
        reference = TfidfVectorizer(
            analyzer=lambda tokens: tokens, vocabulary=vocabulary,
            smooth_idf=True, sublinear_tf=False, norm="l2", use_idf=True, binary=False,
        )
        expected = reference.fit_transform(documents).toarray()
        self.assertEqual(reference.get_feature_names_out().tolist(), list(vocabulary))
        queries = [["dog", "cat", "unknown"], [], ["unknown"]]
        for actual, target in (
            (matrix, expected),
            (transform_tfidf(queries, vocabulary, idf), reference.transform(queries).toarray()),
        ):
            self.assertEqual(actual.shape, target.shape)
            self.assertTrue(np.isfinite(actual).all())
            self.assertLessEqual(np.max(np.abs(actual - target)), 1e-6)

    def test_no_training_words(self):
        for documents in ([], [[], []]):
            with self.assertRaises(ValueError):
                fit_tfidf(documents)

    def test_mismatched_idf(self):
        with self.assertRaises(ValueError):
            transform_tfidf([["cat"]], {"cat": 0, "dog": 1}, np.ones(1))
