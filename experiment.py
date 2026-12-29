"""직접 구현한 TF-IDF와 Scikit-learn 참조 결과의 비교."""

from typing import TextIO

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from tfidf import fit_tfidf

_SETTINGS = {
    "smooth_idf": True, "sublinear_tf": False, "norm": "l2",
    "use_idf": True, "binary": False,
}
_TOLERANCE = 1e-6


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
