import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TEST_FILE = BASE_DIR / "eval" / "test_set.json"
CHUNKS_FILE = BASE_DIR / "data" / "processed" / "final_chunks.json"
OUTPUT_FILE = BASE_DIR / "eval" / "results_improved.json"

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


def keyword_score(question, text):
    query_tokens = set(tokenize(question))
    chunk_tokens = set(tokenize(text))
    if not query_tokens:
        return 0.0
    return len(query_tokens & chunk_tokens) / len(query_tokens)


def extract_clause(question):
    match = re.search(
        r"\bclause\s+(\d{1,2}\.\d{1,2})\b",
        question,
        re.IGNORECASE
    )
    if match:
        return match.group(1)
    return None


def main():
    questions = load_json(TEST_FILE)
    chunks = load_json(CHUNKS_FILE)

    document_questions = [
        q for q in questions if q.get("kind") == "document"
    ]

    results = []
    top1_hits = 0
    top6_hits = 0

    print("KEYWORD + CLAUSE RERANKING")
    print("=" * 60)
    print("Questions:", len(document_questions))
    print("Chunks:", len(chunks))
    print("Gemini API calls: 0")
    print()

    for question in document_questions:
        clause = extract_clause(question["question"])
        ranked = []

        for chunk in chunks:
            lexical = keyword_score(question["question"], chunk["text"])

            exact_clause = bool(
                clause and re.search(
                    r"(?<!\d)" + re.escape(clause) + r"(?!\d)",
                    chunk["text"]
                )
            )

            final_score = lexical + (0.80 if exact_clause else 0.0)

            ranked.append({
                "chunk_id": chunk["chunk_id"],
                "document": chunk["document"],
                "page": int(chunk["page"]),
                "keyword_score": round(lexical, 4),
                "exact_clause_match": exact_clause,
                "final_score": round(final_score, 4)
            })

        ranked.sort(
            key=lambda item: item["final_score"],
            reverse=True
        )

        top_results = ranked[:TOP_K]
        expected = question.get("sources", [])

        def is_hit(item):
            return any(
                item["document"] == source["doc"]
                and item["page"] == int(source["page"])
                for source in expected
            )

        top1 = bool(top_results) and is_hit(top_results[0])
        top6 = any(is_hit(item) for item in top_results)

        top1_hits += int(top1)
        top6_hits += int(top6)

        results.append({
            "id": question["id"],
            "top1_source_hit": top1,
            "top6_source_hit": top6,
            "retrieved": top_results
        })

        print(
            f"{question['id']}: "
            f"Top-1={top1}, Top-6={top6}"
        )

    total = len(document_questions)

    report = {
        "evaluation": "keyword_plus_clause_reranking",
        "api_calls": 0,
        "top_k": TOP_K,
        "document_questions": total,
        "top1_source_hits": top1_hits,
        "top6_source_hits": top6_hits,
        "top1_accuracy_percent": round(100 * top1_hits / total, 2),
        "top6_accuracy_percent": round(100 * top6_hits / total, 2),
        "results": results
    }

    OUTPUT_FILE.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print()
    print("=" * 60)
    print("IMPROVED RETRIEVAL SUMMARY")
    print(f"Top-1: {top1_hits}/{total} "
          f"({report['top1_accuracy_percent']}%)")
    print(f"Top-6: {top6_hits}/{total} "
          f"({report['top6_accuracy_percent']}%)")
    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
