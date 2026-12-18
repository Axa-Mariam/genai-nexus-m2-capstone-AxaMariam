"""Build normalized Gemini embeddings and a fingerprinted FAISS index."""

import hashlib
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from helpdesk.embeddings import EMBEDDING_DIMENSION, EMBEDDING_MODEL, embed_documents


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
CHUNKS_FILE = DATA_DIR / "final_chunks.json"
EMBEDDINGS_FILE = DATA_DIR / "embeddings.npy"
INDEX_FILE = DATA_DIR / "faiss_index.bin"
MANIFEST_FILE = DATA_DIR / "chunk_manifest.json"


def chunks_fingerprint(chunks: list[dict[str, Any]]) -> str:
    """Hash the ordered chunk identity and content used to build this index."""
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
        if not str(chunk["text"]).strip():
            raise ValueError(f"Chunk {chunk['chunk_id']} has empty text.")
    return chunks


def generate_embeddings(chunks: list[dict[str, Any]]) -> np.ndarray:
    texts = [str(chunk["text"]) for chunk in chunks]
    titles = [str(chunk["document"]) for chunk in chunks]
    embeddings = embed_documents(texts, titles)
    if embeddings.ndim != 2 or embeddings.shape != (len(chunks), EMBEDDING_DIMENSION):
        raise ValueError("Embedding matrix shape does not match the number of chunks.")
    return np.asarray(embeddings, dtype="float32")


def create_vector_index(embeddings: np.ndarray):
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Cannot create a FAISS index from an empty embedding matrix.")
    index = faiss.IndexFlatIP(int(embeddings.shape[1]))
    index.add(np.ascontiguousarray(embeddings, dtype="float32"))
    return index


def save_vector_store(chunks, embeddings, index) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    np.save(str(EMBEDDINGS_FILE), embeddings)
    temporary_index = INDEX_FILE.with_suffix(".tmp")
    faiss.write_index(index, str(temporary_index))
    temporary_index.replace(INDEX_FILE)

    manifest = {
        "model_name": EMBEDDING_MODEL,
        "embedding_provider": "google_gemini_api",
        "chunk_count": len(chunks),
        "embedding_dimension": int(embeddings.shape[1]),
        "chunks_sha256": chunks_fingerprint(chunks)
    }
    temporary_manifest = MANIFEST_FILE.with_suffix(".tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary_manifest.replace(MANIFEST_FILE)

    print("\nVECTOR STORE CREATED")
    print(f"Embedding provider: Google Gemini API ({EMBEDDING_MODEL})")
    print(f"Chunks: {len(chunks)}")
    print(f"Vector dimension: {embeddings.shape[1]}")
    print(f"FAISS vectors: {index.ntotal}")
    print(f"Index: {INDEX_FILE}")
    print(f"Manifest: {MANIFEST_FILE}")


def build_vector_store() -> None:
    chunks = load_chunks()
    print(f"Generating embeddings with {EMBEDDING_MODEL} through the Gemini API...")
    print("This uses your GEMINI_API_KEY; no Hugging Face model download or HF_TOKEN is needed.")
    embeddings = generate_embeddings(chunks)
    print("Creating FAISS inner-product index...")
    index = create_vector_index(embeddings)
    save_vector_store(chunks, embeddings, index)


if __name__ == "__main__":
    build_vector_store()
