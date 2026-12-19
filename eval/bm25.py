import json
import math
import re
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent

TEST_FILE = BASE_DIR / "eval" / "test_set.json"
CHUNKS_FILE = BASE_DIR / "data" / "processed" / "final_chunks.json"
BASELINE_FILE = BASE_DIR / "eval" / "results_baseline.json"
OUTPUT_FILE = BASE_DIR / "eval" / "results_bm25.json"

TOP_K = 6
K1 = 1.5
B = 0.75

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


def build_bm25(chunks):
    documents = [tokenize(chunk["text"]) for chunk in chunks]
    frequencies = [Counter(doc) for doc in documents]

    total_documents = len(documents)

    if total_documents == 0:
        raise ValueError("No document chunks were found.")

    document_frequency = Counter()

    for doc in documents:
        document_frequency.update(set(doc))

    average_length = (
        sum(len(doc) for doc in documents) / total_documents
    )

    return frequencies, document_frequency, average_length, total_documents


def bm25_score(query, document_frequency, frequencies,
               average_length, total_documents, document_length):
    query_tokens = set(tokenize(query))

    if not query_tokens:
        return 0.0

    score = 0.0

    for term in query_tokens:
        frequency = frequencies.get(term, 0)

        if frequency == 0:
            continue

        df = document_frequency.get(term, 0)

        idf = math.log(
            1 + (total_documents - df + 0.5) / (df + 0.5)
        )

        length_factor = (
            frequency + K1 * (
                1 - B + B * document_length / average_length
            )
        )

        score += (
            idf * frequency * (K1 + 1) / length_factor
        )

    return score


def matches_expected(result, expected_sources):
    return any(
        result["document"] == source["doc"]
        and result["page"] == int(source["page"])
        for source in expected_sources
    )


def main():
    questions = load_json(TEST_FILE)
    chunks = load_json(CHUNKS_FILE)

    document_questions = [
        item for item in questions
        if item.get("kind") == "document"
    ]

    frequencies, document_frequency, average_length, total_documents = (
        build_bm25(chunks)
    )

    results = []
    top1_hits = 0
    top6_hits = 0

    print("BM25 RETRIEVAL")
    print("=" * 60)
    print("Questions:", len(document_questions))
    print("Document chunks:", len(chunks))
    print("Top K:", TOP_K)
    print("BM25 k1:", K1)
    print("BM25 b:", B)
    print("Gemini API calls: 0")
    print()

    for question in document_questions:
        ranked = []

        for index, chunk in enumerate(chunks):
            score = bm25_score(
                question["question"],
                document_frequency,
                frequencies[index],
                average_length,
                total_documents,
                len(tokenize(chunk["text"]))
            )

            ranked.append({
                "chunk_id": chunk["chunk_id"],
                "document": chunk["document"],
                "page": int(chunk["page"]),
                "bm25_score": round(score, 6)
            })

        ranked.sort(
            key=lambda item: item["bm25_score"],
            reverse=True
        )

        top_results = ranked[:TOP_K]
        expected_sources = question.get("sources", [])

        top1_hit = (
            bool(top_results)
            and matches_expected(top_results[0], expected_sources)
        )

        top6_hit = any(
            matches_expected(item, expected_sources)
            for item in top_results
        )

        top1_hits += int(top1_hit)
        top6_hits += int(top6_hit)

        results.append({
            "id": question["id"],
            "question": question["question"],
            "top1_source_hit": top1_hit,
            "top6_source_hit": top6_hit,
            "expected_sources": expected_sources,
            "retrieved": top_results
        })

        print(
            f"{question['id']}: "
            f"Top-1={top1_hit}, Top-6={top6_hit}"
        )

        if top_results:
            first = top_results[0]
            print(
                f"    Rank 1: {first['document']} "
                f"(page {first['page']}, "
                f"score={first['bm25_score']})"
            )

    total = len(document_questions)

    if total == 0:
        raise ValueError("No document questions found in test_set.json.")

    report = {
        "evaluation": "offline_bm25_retrieval",
        "api_calls": 0,
        "bm25_k1": K1,
        "bm25_b": B,
        "top_k": TOP_K,
        "document_questions": total,
        "top1_source_hits": top1_hits,
        "top6_source_hits": top6_hits,
        "top1_accuracy_percent": round(100 * top1_hits / total, 2),
        "top6_accuracy_percent": round(100 * top6_hits / total, 2),
        "results": results
    }

    OUTPUT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print()
    print("=" * 60)
    print("BM25 SUMMARY")
    print(
        f"Top-1 source accuracy: {top1_hits}/{total} "
        f"({report['top1_accuracy_percent']}%)"
    )
    print(
        f"Top-6 source accuracy: {top6_hits}/{total} "
        f"({report['top6_accuracy_percent']}%)"
    )
    print("Saved to:", OUTPUT_FILE)

    if BASELINE_FILE.exists():
        baseline = load_json(BASELINE_FILE)

        print()
        print("=" * 60)
        print("KEYWORD BASELINE vs BM25")

        print(
            "Top-1: "
            f"{baseline['top1_accuracy_percent']}% -> "
            f"{report['top1_accuracy_percent']}%"
        )

        print(
            "Top-6: "
            f"{baseline['top6_accuracy_percent']}% -> "
            f"{report['top6_accuracy_percent']}%"
        )

        print(
            "Top-1 change:",
            round(
                report["top1_accuracy_percent"]
                - baseline["top1_accuracy_percent"], 2
            ),
            "percentage points"
        )

        print(
            "Top-6 change:",
            round(
                report["top6_accuracy_percent"]
                - baseline["top6_accuracy_percent"], 2
            ),
            "percentage points"
        )


if __name__ == "__main__":
    main()
