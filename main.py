"""준비된 영어 리뷰에서 검색어와 유사한 문서를 출력한다."""

import argparse
import csv

from document_searcher.preprocessing import load_documents
from document_searcher.search import DocumentSearch


def main() -> None:
    parser = argparse.ArgumentParser(description="영어 리뷰 검색")
    parser.add_argument("--query", required=True, help="영어 검색어")
    parser.add_argument("--topk", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()

    try:
        documents, _ = load_documents("data/processed/reviews.csv")
    except (OSError, csv.Error, ValueError) as error:
        parser.error(f"리뷰 CSV를 읽을 수 없습니다. {error}")

    results = DocumentSearch(documents).search(args.query)
    for score, doc_id, snippet in results[:args.topk]:
        print(f"{score:.6f}\t{doc_id}\t{snippet}")


if __name__ == "__main__":
    main()
