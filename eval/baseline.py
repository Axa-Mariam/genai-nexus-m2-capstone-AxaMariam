import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TEST_FILE = BASE_DIR / "eval" / "test_set.json"
CHUNKS_FILE = BASE_DIR / "data" / "processed" / "final_chunks.json"
OUTPUT_FILE = BASE_DIR / "eval" / "results_baseline.json"

TOP_K = 6

STOP_WORDS = {
    "what", "is", "the", "a", "an", "of", "in", "to", "for",
    "do", "does", "i", "my", "me", "can", "how", "much",
    "many", "are", "was", "were", "be", "am", "and", "or",
    "on", "from", "with", "will", "it", "this", "that",
    "should", "would", "could", "please", "tell", "about"
}


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def tokenize(text):
    words = re.findall(r"\d+(?:\.\d+)+|[a-z]+|\d+", text.lower())
    return [word for word in words if word not in STOP_WORDS]


def keyword_score(question, chunk_text):
    query_tokens = set(tokenize(question))
    chunk_tokens = set(tokenize(chunk_text))

    if not query_tokens:
        return 0.0

    return len(query_tokens & chunk_tokens) / len(query_tokens)


def main():
    questions = load_json(TEST_FILE)
    chunks = load_json(CHUNKS_FILE)

    document_questions = [
        item for item in questions if item.get("kind") == "document"
    ]

    results = []
    top1_hits = 0
    top6_hits = 0

    print(" KEYWORD-ONLY BASELINE")
    print("=" * 60)
    print("Questions:", len(document_questions))
    print("Document chunks:", len(chunks))
    print("Top K:", TOP_K)
    print("Gemini API calls: 0")
    print()

    for question in document_questions:
        ranked = []

        for chunk in chunks:
            score = keyword_score(question["question"], chunk["text"])

            ranked.append({
                "chunk_id": chunk["chunk_id"],
                "document": chunk["document"],
                "page": int(chunk["page"]),
                "keyword_score": round(score, 4)
            })

        ranked.sort(
            key=lambda item: item["keyword_score"],
            reverse=True
        )

        top_results = ranked[:TOP_K]
        expected_sources = question.get("sources", [])

        def matches_expected(result):
            return any(
                result["document"] == source["doc"]
                and result["page"] == int(source["page"])
                for source in expected_sources
            )

        top1_hit = bool(top_results) and matches_expected(top_results[0])
        top6_hit = any(matches_expected(item) for item in top_results)

        top1_hits += int(top1_hit)
        top6_hits += int(top6_hit)

        result = {
            "id": question["id"],
            "question": question["question"],
            "top1_source_hit": top1_hit,
            "top6_source_hit": top6_hit,
            "expected_sources": expected_sources,
            "retrieved": top_results
        }

        results.append(result)

        print(
            f"{question['id']}: "
            f"Top-1 source hit={top1_hit}, "
            f"Top-6 source hit={top6_hit}"
        )

    total = len(document_questions)

    report = {
        "evaluation": "keyword_only_retrieval_baseline",
        "api_calls": 0,
        "top_k": TOP_K,
        "document_questions": total,
        "top1_source_hits": top1_hits,
        "top6_source_hits": top6_hits,
        "top1_accuracy_percent": round(100 * top1_hits / total, 2),
        "top6_accuracy_percent": round(100 * top6_hits / total, 2),
        "results": results
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print()
    print("=" * 60)
    print("BASELINE SUMMARY")
    print(f"Top-1 source accuracy: {top1_hits}/{total} "
          f"({report['top1_accuracy_percent']}%)")
    print(f"Top-6 source accuracy: {top6_hits}/{total} "
          f"({report['top6_accuracy_percent']}%)")
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
