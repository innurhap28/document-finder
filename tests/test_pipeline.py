import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from matplotlib.figure import Figure
from matplotlib.image import imread
from sklearn.feature_extraction.text import TfidfVectorizer

from document_searcher.experiment import (
    evaluate_classifier,
    run_experiment,
    save_confusion_matrix,
    validate_tfidf,
)
from document_searcher.preprocessing import load_documents, preprocess
from document_searcher.search import DocumentSearch
from document_searcher.tfidf import fit_tfidf, transform_tfidf
from main import main


class SearchCliTests(unittest.TestCase):
    def test_ranked_output(self):
        documents = {str(i): "Game" for i in range(5)}
        documents["5"] = "Battery life!"
        with patch("main.load_documents", return_value=(documents, [])), \
                patch("sys.argv", ["main.py", "--query", "BATTERY life", "--topk", "2"]), \
                patch("sys.stdout", new_callable=StringIO) as output:
            main()
        self.assertEqual(output.getvalue().splitlines(), [
            "1.000000\t5\tBattery life!", "0.000000\t0\tGame",
        ])

    def test_invalid_arguments_and_missing_csv(self):
        for args in ([], ["--query", "game", "--topk", "0"],
                     ["--query", "game", "--topk", "6"], ["--query", "game"]):
            with self.subTest(args=args), patch("sys.argv", ["main.py", *args]), \
                    patch("main.load_documents", side_effect=FileNotFoundError) as load, \
                    patch("sys.stderr", StringIO()), self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(load.call_count, int(len(args) == 2))


class DocumentLoadTests(unittest.TestCase):
    def _load(self, contents):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "documents.csv"
            path.write_text(contents, encoding="utf-8")
            return load_documents(path)

    def test_valid_rows_keep_label_order(self):
        rows = 'id,text,label\n z ,"Space, flight", science \n'
        rows += "".join(f"{i},Game {i},sports\n" for i in range(499))
        documents, labels = self._load(rows)
        self.assertEqual(len(documents), 500)
        self.assertEqual(list(documents.items())[0], ("z", "Space, flight"))
        self.assertEqual(labels, ["science"] + ["sports"] * 499)

    def test_limits_after_filtering(self):
        rows = "id,text,label\n" + "".join(
            f"{i},Game {i},sports\n" for i in range(499)
        )
        invalid = ",News,science\nx, ,science\ny,the !,science\nz,News, \n"
        with self.assertRaisesRegex(ValueError, "500"):
            self._load(rows + invalid)
        with self.assertRaisesRegex(ValueError, "범주"):
            self._load(rows + invalid + "last,Game,sports\n")

    def test_invalid_structure_and_duplicate_ids(self):
        for contents, reason in [
            ("text,label\n", "헤더"),
            ("id,text,label\nx,News,science,extra\n", "열 수"),
            ("id,text,label\nx,News,science\n x ,Game,sports\n", "중복"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self._load(contents)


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


class ValidationTests(unittest.TestCase):
    def test_log_with_repetitions_single_letters_and_empty_row(self):
        log = StringIO()
        self.assertTrue(validate_tfidf([["z", "z", "cat"], [], ["cat"]], log))
        for field in ("smooth_idf=True", "sublinear_tf=False", "norm='l2'",
                      "use_idf=True", "binary=False", "shape=(3, 2)",
                      "max_error=", "mean_error=", "PASS"):
            self.assertIn(field, log.getvalue())

    def test_error_limit_and_nonfinite_values(self):
        for error, passed in ((1e-6, True), (1.001e-6, False),
                              (np.nan, False), (np.inf, False)):
            matrix = np.array([[1.0], [error]])
            log = StringIO()
            with self.subTest(error=error), patch(
                "document_searcher.experiment.fit_tfidf", return_value=({"cat": 0}, np.ones(1), matrix)
            ):
                self.assertEqual(validate_tfidf([["cat"], []], log), passed)
                self.assertEqual(log.getvalue().splitlines()[-1], "PASS" if passed else "FAIL")

    def test_rejects_shape_and_column_mismatches_before_comparison(self):
        for vocabulary, matrix in (({"cat": 0, "dog": 1}, np.ones((1, 2))),
                                   ({"dog": 0, "cat": 1}, np.eye(2))):
            log = StringIO()
            with self.subTest(vocabulary=vocabulary), patch(
                "document_searcher.experiment.fit_tfidf", return_value=(vocabulary, np.ones(2), matrix)
            ):
                self.assertFalse(validate_tfidf([["cat"], ["dog"]], log))
                self.assertIn("FAIL", log.getvalue())
                self.assertNotIn("max_error", log.getvalue())


class SearchTests(unittest.TestCase):
    def test_top_five_scores_and_original_snippets(self):
        documents = {
            "f": "dog", "e": "cat dog dog", "d": "cat dog",
            "c": "cat cat dog", "b": "CAT!" + " " * 150, "a": "cat",
        }
        results = DocumentSearch(documents).search("The CAT, unknown!")
        # 고양이와 개를 나타내는 단어의 문서 빈도는 각각 5와 4다.
        cat, dog = 1 + np.log(7 / 6), 1 + np.log(7 / 5)
        expected = [1, 1, 2 * cat / np.hypot(2 * cat, dog),
                    cat / np.hypot(cat, dog), cat / np.hypot(cat, 2 * dog)]
        np.testing.assert_allclose([score for score, _, _ in results], expected)
        self.assertEqual(
            [(key, snippet) for _, key, snippet in results],
            [(key, documents[key][:120]) for key in "abcde"],
        )

    def test_orthogonal_and_zero_vectors(self):
        index = DocumentSearch({"b": "dog", "a": "", "c": "cat"})
        self.assertEqual(index.search("cat"), [
            (1.0, "c", "cat"), (0.0, "a", ""), (0.0, "b", "dog"),
        ])
        for query in ("", "the and", "unknown"):
            with self.subTest(query=query):
                self.assertEqual(index.search(query), [
                    (0.0, "a", ""), (0.0, "b", "dog"), (0.0, "c", "cat"),
                ])

    def test_empty_vocabulary(self):
        with self.assertRaises(ValueError):
            DocumentSearch({"a": "the"})


class ClassificationTests(unittest.TestCase):
    def test_reproducible_split_and_training_only_vocabulary(self):
        labels = ["sport", "tech"] * 250
        documents = [[label, str(i)] for i, label in enumerate(labels)]
        with patch("document_searcher.experiment.fit_tfidf", wraps=fit_tfidf) as fit:
            result = evaluate_classifier(documents, labels)
        fit.assert_called_once()
        training = fit.call_args.args[0]
        self.assertEqual(len(training), 400)
        self.assertEqual(len(set(result.test_indices)), 100)
        self.assertTrue(set(row[1] for row in training).isdisjoint(
            map(str, result.test_indices)
        ))
        repeat = evaluate_classifier(documents, labels)
        np.testing.assert_array_equal(result.test_indices, repeat.test_indices)
        np.testing.assert_array_equal(result.predictions, np.array(labels)[result.test_indices])
        np.testing.assert_array_equal(result.confusion, [[50, 0], [0, 50]])
        self.assertEqual((result.accuracy, result.macro_f1), (1, 1))

    def test_indistinguishable_documents(self):
        result = evaluate_classifier([["news"]] * 20, ["b"] * 5 + ["a"] * 15)
        np.testing.assert_array_equal(result.classes, ["a", "b"])
        np.testing.assert_array_equal(result.confusion, [[3, 0], [1, 0]])
        self.assertEqual(result.accuracy, 0.75)
        self.assertAlmostEqual(result.macro_f1, 3 / 7)

    def test_confusion_matrix_png(self):
        result = evaluate_classifier([["news"]] * 20, ["b"] * 5 + ["a"] * 15)
        with TemporaryDirectory() as directory, patch("document_searcher.experiment.Figure") as create:
            figure = create.return_value = Figure()
            path = Path(directory) / "confusion_matrix.png"
            save_confusion_matrix(result, path)
            self.assertGreater(imread(path).size, 0)

        axes = figure.axes[0]
        np.testing.assert_array_equal(axes.images[0].get_array(), [[3, 0], [1, 0]])
        for ticks in (axes.get_xticklabels(), axes.get_yticklabels()):
            self.assertEqual([tick.get_text() for tick in ticks], ["a", "b"])
        self.assertEqual(axes.get_xlabel(), "Predicted label")
        self.assertEqual(axes.get_ylabel(), "True label")

    def test_invalid_labels_and_infeasible_splits(self):
        for labels in ([], ["a"] * 10, ["a"] * 9 + ["b"], ["a", "b"] * 2,
                       ["a"] * 98 + ["b"] * 2, ["a", " "] * 5, ["a", None] * 5):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                evaluate_classifier([["news"]] * len(labels), labels)
        with self.assertRaises(ValueError):
            evaluate_classifier([["news"]], ["a", "b"] * 5)


class ExperimentTests(unittest.TestCase):
    def test_outputs_and_misclassified_ids(self):
        documents = {f"id{i}": "News!" for i in range(20)}
        labels = ["b"] * 5 + ["a"] * 15
        with TemporaryDirectory() as directory, patch("document_searcher.experiment._RESULTS", Path(directory)), \
                patch("document_searcher.experiment.load_documents", return_value=(documents, labels)), \
                patch("sys.stdout", new_callable=StringIO) as output:
            run_experiment()
            self.assertIn("PASS", (Path(directory) / "tfidf_validation.txt").read_text())
            self.assertGreater(imread(Path(directory) / "confusion_matrix.png").size, 0)
        metrics, header, error = output.getvalue().splitlines()
        self.assertEqual(metrics, "Accuracy=0.750000, Macro F1=0.428571")
        self.assertRegex(error, r"^id[0-4]\tb\ta$")

    def test_failed_validation_stops_classification(self):
        with TemporaryDirectory() as directory, patch("document_searcher.experiment._RESULTS", Path(directory)), \
                patch("document_searcher.experiment.load_documents", return_value=({"1": "News"}, ["a"])), \
                patch("document_searcher.experiment.validate_tfidf", return_value=False), \
                patch("document_searcher.experiment.evaluate_classifier") as evaluate:
            with self.assertRaisesRegex(ValueError, "TF-IDF"):
                run_experiment()
            evaluate.assert_not_called()
