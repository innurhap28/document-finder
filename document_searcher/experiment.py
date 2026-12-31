"""직접 구현한 TF-IDF와 Scikit-learn 참조 결과의 비교 및 문서 분류 평가."""

from pathlib import Path
from typing import NamedTuple, TextIO

import numpy as np
from matplotlib.figure import Figure
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from .preprocessing import load_documents, preprocess
from .tfidf import fit_tfidf, transform_tfidf


class ClassificationResult(NamedTuple):
    test_indices: np.ndarray
    predictions: np.ndarray
    classes: np.ndarray
    accuracy: float
    macro_f1: float
    confusion: np.ndarray



_SETTINGS = {
    "smooth_idf": True, "sublinear_tf": False, "norm": "l2",
    "use_idf": True, "binary": False,
}
_TOLERANCE = 1e-6
_RESULTS = Path("results")


def run_experiment() -> None:
    """리뷰 전체의 벡터화를 검증한 뒤 분류 지표와 오분류 ID를 출력한다."""
    documents, labels = load_documents("data/processed/reviews.csv")
    tokens = [preprocess(text) for text in documents.values()]
    _RESULTS.mkdir(exist_ok=True)
    with (_RESULTS / "tfidf_validation.txt").open("w", encoding="utf-8") as log:
        if not validate_tfidf(tokens, log):
            raise ValueError("TF-IDF 검증에 실패했습니다. 검증 로그를 확인하세요.")

    result = evaluate_classifier(tokens, labels)
    save_confusion_matrix(result, _RESULTS / "confusion_matrix.png")
    print(f"Accuracy={result.accuracy:.6f}, Macro F1={result.macro_f1:.6f}")
    ids = list(documents)
    print("오분류 ID\t정답\t예측")
    for index, prediction in zip(result.test_indices, result.predictions):
        if labels[index] != prediction:
            print(f"{ids[index]}\t{labels[index]}\t{prediction}")


def validate_tfidf(documents: list[list[str]], log: TextIO) -> bool:
    """같은 토큰을 독립적으로 벡터화하고 비교 결과를 기록해 통과 여부를 반환한다."""
    vocabulary, _, matrix = fit_tfidf(documents)
    reference = TfidfVectorizer(analyzer=lambda tokens: tokens, **_SETTINGS)
    expected = reference.fit_transform(documents)
    settings = ", ".join(f"{key}={value!r}" for key, value in _SETTINGS.items())
    print(f"sklearn TfidfVectorizer (pretokenized): {settings}", file=log)
    print(f"shape={matrix.shape}, tolerance={_TOLERANCE:g}", file=log)
    if matrix.shape != expected.shape:
        print(f"FAIL: reference shape={expected.shape}", file=log)
        return False
    if vocabulary != reference.vocabulary_:
        print("FAIL: vocabulary mismatch", file=log)
        return False

    errors = np.abs(matrix - expected.toarray())
    maximum = float(errors.max())
    print(f"max_error={maximum!r}, mean_error={float(errors.mean())!r}", file=log)
    passed = bool(np.isfinite(errors).all() and maximum <= _TOLERANCE)
    print("PASS" if passed else "FAIL", file=log)
    return passed


def evaluate_classifier(
    documents: list[list[str]], labels: list[str]
) -> ClassificationResult:
    """토큰 문서를 8:2로 분할해 평가한다. 혼동 행렬의 행은 정답, 열은 예측이다."""
    if len(documents) != len(labels) or any(
        not isinstance(label, str) or not label.strip() for label in labels
    ):
        raise ValueError("문서마다 유효한 분류 레이블이 필요합니다.")
    targets = np.asarray(labels)
    classes, counts = np.unique(targets, return_counts=True)
    if len(classes) < 2 or counts.min() < 2:
        raise ValueError("두 개 이상의 범주에 각각 두 문서 이상이 필요합니다.")

    train, test = train_test_split(
        np.arange(len(documents)), test_size=0.2, random_state=42, stratify=targets
    )
    if len(np.unique(targets[test])) != len(classes):
        raise ValueError("평가 자료에 모든 범주가 포함되어야 합니다.")

    vocabulary, idf, features = fit_tfidf([documents[i] for i in train])
    model = LogisticRegression(random_state=42).fit(features, targets[train])
    predicted = model.predict(
        transform_tfidf([documents[i] for i in test], vocabulary, idf)
    )
    actual = targets[test]
    return ClassificationResult(
        test, predicted, classes,
        accuracy_score(actual, predicted),
        f1_score(actual, predicted, average="macro"),
        confusion_matrix(actual, predicted, labels=classes),
    )


def save_confusion_matrix(result: ClassificationResult, path: str | Path) -> None:
    """평가에 사용한 범주 순서로 행은 정답, 열은 예측인 PNG를 저장한다."""
    figure = Figure(layout="constrained")
    display = ConfusionMatrixDisplay(result.confusion, display_labels=result.classes)
    display.plot(ax=figure.subplots(), cmap="Blues", values_format="d", colorbar=False)
    figure.savefig(path, format="png")



if __name__ == "__main__":
    run_experiment()
