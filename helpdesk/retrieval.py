"""Hybrid Gemini-semantic/keyword retrieval with clause and stale-index checks."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from helpdesk.embeddings import EMBEDDING_DIMENSION, EMBEDDING_MODEL, embed_query


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
CHUNKS_FILE = DATA_DIR / "final_chunks.json"
INDEX_FILE = DATA_DIR / "faiss_index.bin"
MANIFEST_FILE = DATA_DIR / "chunk_manifest.json"
TOP_K = 6

STOP_WORDS = {
    "what", "is", "the", "a", "an", "of", "in", "to", "for", "do", "does",
    "i", "my", "me", "can", "how", "much", "many", "are", "was", "were",
    "be", "am", "and", "or", "on", "from", "with", "will", "it", "this",
    "that", "should", "would", "could", "please", "tell", "about", "clause"
}


def _chunks_fingerprint(chunks: list[dict[str, Any]]) -> str:
    stable_payload = [
        {
            "chunk_id": item["chunk_id"],
            "document": item["document"],
            "page": int(item["page"]),
            "text": item["text"]
        }
        for item in chunks
    ]
    encoded = json.dumps(stable_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_chunks() -> list[dict[str, Any]]:
    if not CHUNKS_FILE.is_file():
        raise FileNotFoundError(f"{CHUNKS_FILE} not found. Run helpdesk.chunking first.")
    with CHUNKS_FILE.open("r", encoding="utf-8-sig") as file:
        chunks = json.load(file)
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("final_chunks.json must contain a non-empty list.")
    for position, chunk in enumerate(chunks):
        for key in ("chunk_id", "document", "page", "text"):
            if key not in chunk:
                raise ValueError(f"Chunk at position {position} is missing '{key}'.")
    return chunks


def load_vector_index(chunks: list[dict[str, Any]]):
    if not INDEX_FILE.is_file():
        raise FileNotFoundError(f"{INDEX_FILE} not found. Run helpdesk.vector_store first.")
    if not MANIFEST_FILE.is_file():
        raise ValueError(
            "chunk_manifest.json is missing. Run helpdesk.vector_store to rebuild the Gemini index."
        )

    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8-sig"))
    expected_fingerprint = _chunks_fingerprint(chunks)
    if manifest.get("embedding_provider") != "google_gemini_api":
        raise ValueError("The saved index was not built with Gemini embeddings. Rebuild the vector store.")
    if manifest.get("model_name") != EMBEDDING_MODEL:
        raise ValueError("Embedding model differs from the saved index. Rebuild the vector store.")
    if manifest.get("chunk_count") != len(chunks):
        raise ValueError("Saved index chunk count differs from final_chunks.json. Rebuild the vector store.")
    if manifest.get("chunks_sha256") != expected_fingerprint:
        raise ValueError("Saved index content/order does not match final_chunks.json. Rebuild the vector store.")
    if manifest.get("embedding_dimension") != EMBEDDING_DIMENSION:
        raise ValueError("Configured Gemini embedding dimension differs from the saved index. Rebuild it.")

    index = faiss.read_index(str(INDEX_FILE))
    if index.ntotal != len(chunks):
        raise ValueError("FAISS vector count does not match final_chunks.json. Rebuild the vector store.")
    if index.d != EMBEDDING_DIMENSION:
        raise ValueError("FAISS dimension does not match the configured Gemini dimension. Rebuild it.")
    return index


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"\d+(?:\.\d+)+|[a-zA-Z]+|\d+", text.lower())
    return [token for token in tokens if token not in STOP_WORDS]


def keyword_score(question: str, text: str) -> float:
    query_tokens = set(tokenize(question))
    if not query_tokens:
        return 0.0
    document_tokens = set(tokenize(text))
    return len(query_tokens.intersection(document_tokens)) / len(query_tokens)


def extract_clause_number(question: str) -> str | None:
    match = re.search(r"\bclause\s+(\d{1,2}\.\d{1,2})\b", question, re.IGNORECASE)
    if match:
        return match.group(1)
    if re.fullmatch(r"\s*\d{1,2}\.\d{1,2}\s*", question):
        return question.strip()
    return None


def clause_score(question: str, text: str) -> float:
    clause_number = extract_clause_number(question)
    if not clause_number:
        return 0.0
    pattern = r"(?<!\d)" + re.escape(clause_number) + r"(?!\d)"
    return 1.0 if re.search(pattern, text) else 0.0


def generate_query_embedding(question: str) -> np.ndarray:
    vector = embed_query(question)
    return np.asarray(vector, dtype="float32")


def retrieve_documents(question: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")
    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    chunks = load_chunks()
    index = load_vector_index(chunks)
    query_vector = generate_query_embedding(question)
    if query_vector.ndim != 2 or query_vector.shape[1] != index.d:
        raise ValueError("Query embedding dimension does not match the FAISS index.")

    similarities, indices = index.search(query_vector, index.ntotal)
    ranked = []
    has_explicit_clause = extract_clause_number(question) is not None

    for position, chunk_index in enumerate(indices[0]):
        if chunk_index < 0:
            continue
        chunk = chunks[int(chunk_index)]
        cosine_similarity = float(similarities[0][position])
        semantic_score = max(0.0, min(1.0, (cosine_similarity + 1.0) / 2.0))
        lexical_score = keyword_score(question, chunk["text"])
        exact_clause = clause_score(question, chunk["text"])

        # No blanket preference for newer circulars: source precedence is decided
        # from the explicit replacement wording in the retrieved documents.
        final_score = 0.70 * semantic_score + 0.30 * lexical_score
        if has_explicit_clause and exact_clause:
            final_score += 0.80

        ranked.append({
            "chunk_id": chunk["chunk_id"],
            "document": chunk["document"],
            "document_date": chunk.get("document_date"),
            "page": int(chunk["page"]),
            "text": chunk["text"],
            "semantic_score": round(semantic_score, 4),
            "keyword_score": round(lexical_score, 4),
            "exact_clause_match": bool(exact_clause),
            "final_score": round(final_score, 4)
        })

    ranked.sort(key=lambda item: item["final_score"], reverse=True)
    return ranked[:min(top_k, len(ranked))]


def display_results(results: list[dict[str, Any]]) -> None:
    if not results:
        print("No relevant document chunks found.")
        return
    print("\nRETRIEVAL RESULTS")
    print("=" * 60)
    for rank, result in enumerate(results, start=1):
        print(f"\nResult {rank}: {result['document']} (page {result['page']})")
        print("Date:", result["document_date"])
        print("Semantic:", result["semantic_score"], "Keyword:", result["keyword_score"])
        print("Exact clause:", result["exact_clause_match"], "Final:", result["final_score"])
        print(result["text"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NFIT Student Help Desk retrieval test")
    parser.add_argument("question", nargs="+", help="Question or clause reference to search")
    args = parser.parse_args()
    display_results(retrieve_documents(" ".join(args.question)))
