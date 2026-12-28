"""영어 뉴스 본문과 검색어에 공통으로 적용하는 전처리."""

import re

_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "for", "in", "on", "to",
    "is", "are", "was", "were",
}


def preprocess(text: str) -> list[str]:
    """영문자와 숫자로 구성된 토큰에서 불용어를 빼고 순서와 중복을 유지한다."""
    words = re.sub(r"[^A-Za-z0-9]+", " ", text).lower().split()
    return [word for word in words if word not in _STOPWORDS]
