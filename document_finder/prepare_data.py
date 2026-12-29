"""검토한 UCI Sentiment Labelled Sentences 원본 ZIP에서 리뷰 500건을 추출한다."""

import csv
import hashlib
import re
from pathlib import Path
from zipfile import ZipFile

from .preprocessing import preprocess

_ARCHIVE = Path("data/raw/uci.zip")
_SHA256 = "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"
_OUTPUT = Path("data/processed/reviews.csv")
_EXCLUDED = {32, 68, 113, 200, 376, 505}


def main() -> None:
    """검토한 버전과 행 순서를 유지하고 전처리 후 중복 문서는 한 번만 사용한다."""
    if hashlib.sha256(_ARCHIVE.read_bytes()).hexdigest() != _SHA256:
        raise ValueError("검토한 UCI 원본과 다른 파일입니다.")
    with ZipFile(_ARCHIVE) as archive:
        source = archive.read("sentiment labelled sentences/amazon_cells_labelled.txt")

    rows = []
    seen = set()
    for number, line in enumerate(source.decode("utf-8").splitlines(), 1):
        text, label = line.strip().split("\t")
        if number in _EXCLUDED or not re.fullmatch(r"[A-Za-z .,!?'-]+", text):
            continue
        tokens = tuple(preprocess(text))
        if not tokens or tokens in seen:
            continue
        seen.add(tokens)
        rows.append((number, text, label))
        if len(rows) == 500:
            break

    _OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with _OUTPUT.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["id", "text", "label"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
