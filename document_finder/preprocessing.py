"""영어 문서 본문과 검색어에 공통으로 적용하는 전처리."""

import csv
import re
from pathlib import Path

_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "for", "in", "on", "to",
    "is", "are", "was", "were",
}


def preprocess(text: str) -> list[str]:
    """영문자와 숫자로 구성된 토큰에서 불용어를 빼고 순서와 중복을 유지한다."""
    words = re.sub(r"[^A-Za-z0-9]+", " ", text).lower().split()
    return [word for word in words if word not in _STOPWORDS]


def load_documents(path: str | Path) -> tuple[dict[str, str], list[str]]:
    """사용 권한과 개인정보 검토를 마친 CSV에서 ID별 본문과 같은 순서의 레이블을 읽는다."""
    documents = {}
    labels = []
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        rows = csv.reader(source, strict=True)
        if next(rows, None) != ["id", "text", "label"]:
            raise ValueError("CSV 헤더는 id,text,label 순서여야 합니다.")
        for row in rows:
            if not row:
                continue
            if len(row) != 3:
                raise ValueError(f"CSV {rows.line_num}행의 열 수가 올바르지 않습니다.")
            doc_id, text, label = (value.strip() for value in row)
            if not doc_id or not label or not preprocess(text):
                continue
            if doc_id in documents:
                raise ValueError("문서 ID가 중복되었습니다.")
            documents[doc_id] = text
            labels.append(label)

    if len(documents) < 500:
        raise ValueError("유효한 문서가 500개 이상 필요합니다.")
    if len(set(labels)) < 2:
        raise ValueError("두 개 이상의 범주가 필요합니다.")
    return documents, labels
