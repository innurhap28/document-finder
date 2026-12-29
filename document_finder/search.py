"""영어 문서의 TF-IDF 코사인 유사도 검색."""

import numpy as np

from .preprocessing import preprocess
from .tfidf import fit_tfidf, transform_tfidf


class DocumentSearch:
    def __init__(self, documents: dict[str, str]):
        """문서 ID와 원문으로 검색 색인을 만든다. 빈 어휘는 거부한다."""
        self._ids = sorted(documents)
        texts = [documents[key] for key in self._ids]
        self._snippets = [text[:120] for text in texts]
        self._vocabulary, self._idf, self._matrix = fit_tfidf(
            [preprocess(text) for text in texts]
        )

    def search(self, query: str) -> list[tuple[float, str, str]]:
        """점수 내림차순, 동점은 ID 오름차순으로 최대 5건을 반환한다."""
        vector = transform_tfidf([preprocess(query)], self._vocabulary, self._idf)[0]
        # 두 벡터 모두 L2 정규화되어 내적이 코사인 유사도다. 영벡터는 0점이다.
        scores = self._matrix @ vector
        best = np.argsort(-scores, kind="stable")[:5]
        return [
            (float(scores[i]), self._ids[i], self._snippets[i]) for i in best
        ]
