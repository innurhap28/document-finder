"""전처리된 문서의 단어 빈도와 평활화 IDF를 이용한 벡터화."""

import numpy as np


def fit_tfidf(
    documents: list[list[str]],
) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    """어휘의 열 번호, IDF, L2 정규화 행렬을 반환한다. 빈 어휘는 거부한다."""
    words = sorted({word for document in documents for word in document})
    if not words:
        raise ValueError("학습할 단어가 없습니다.")
    vocabulary = {word: index for index, word in enumerate(words)}
    counts = _term_counts(documents, vocabulary)
    df = np.count_nonzero(counts, axis=0)
    idf = np.log((1 + len(documents)) / (1 + df)) + 1
    return vocabulary, idf, _weight_and_normalize(counts, idf)


def transform_tfidf(
    documents: list[list[str]], vocabulary: dict[str, int], idf: np.ndarray
) -> np.ndarray:
    """학습한 어휘와 IDF를 유지하고 미등록 단어는 무시한다."""
    if idf.shape != (len(vocabulary),):
        raise ValueError("어휘와 IDF의 크기가 다릅니다.")
    return _weight_and_normalize(_term_counts(documents, vocabulary), idf)


def _term_counts(documents, vocabulary):
    counts = np.zeros((len(documents), len(vocabulary)))
    for row, document in enumerate(documents):
        for word in document:
            if word in vocabulary:
                counts[row, vocabulary[word]] += 1
    return counts


def _weight_and_normalize(counts, idf):
    counts *= idf
    norms = np.linalg.norm(counts, axis=1, keepdims=True)
    return np.divide(counts, norms, out=counts, where=norms != 0)
