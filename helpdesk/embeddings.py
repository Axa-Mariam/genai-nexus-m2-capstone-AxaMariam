"""Gemini Embedding 2 helpers shared by indexing and query retrieval."""

import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
EMBEDDING_DIMENSION = int(os.getenv("GEMINI_EMBEDDING_DIMENSION", "768"))
BATCH_SIZE = 64
_client = None


def get_embedding_client():
    """Create the Gemini client only when embeddings are requested."""
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add your Gemini API key to the local .env file."
            )
        _client = genai.Client(api_key=api_key)
    return _client


def _format_document(text: str, title: str | None = None) -> str:
    """Use Gemini Embedding 2's documented document-side retrieval format."""
    safe_title = (title or "none").replace("\n", " ").strip() or "none"
    return f"title: {safe_title} | text: {text}"


def _format_query(text: str) -> str:
    """Use the documented question-answering query prefix for asymmetric RAG."""
    return f"task: question answering | query: {text}"


def _embed_formatted_contents(formatted_texts: list[str]) -> np.ndarray:
    if not formatted_texts:
        raise ValueError("At least one text is required to generate embeddings.")

    client = get_embedding_client()
    all_vectors: list[list[float]] = []

    # Gemini Embedding 2 returns one embedding per Content object. Passing plain
    # strings/parts together would aggregate them into one vector, which is not
    # suitable for a FAISS index containing one vector per chunk.
    for start in range(0, len(formatted_texts), BATCH_SIZE):
        batch = formatted_texts[start:start + BATCH_SIZE]
        contents = [
            types.Content(parts=[types.Part.from_text(text=value)])
            for value in batch
        ]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=contents,
            config=types.EmbedContentConfig(
                output_dimensionality=EMBEDDING_DIMENSION
            ),
        )
        returned = getattr(response, "embeddings", None)
        if returned is None or len(returned) != len(batch):
            raise RuntimeError(
                "Gemini returned an unexpected number of embeddings. "
                "No vector index was created."
            )
        for item in returned:
            values = getattr(item, "values", None)
            if values is None:
                raise RuntimeError("Gemini returned an embedding without vector values.")
            all_vectors.append(list(values))

    vectors = np.asarray(all_vectors, dtype="float32")
    if vectors.ndim != 2 or vectors.shape != (len(formatted_texts), EMBEDDING_DIMENSION):
        raise ValueError(
            f"Expected embedding shape ({len(formatted_texts)}, {EMBEDDING_DIMENSION}), "
            f"received {vectors.shape}."
        )
    if not np.isfinite(vectors).all():
        raise ValueError("Gemini returned non-finite embedding values.")

    # Normalize explicitly so FAISS inner product is cosine similarity.
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Gemini returned a zero-length embedding vector.")
    return np.ascontiguousarray(vectors / norms, dtype="float32")


def embed_documents(texts: list[str], titles: list[str] | None = None) -> np.ndarray:
    if titles is None:
        titles = [None] * len(texts)
    if len(titles) != len(texts):
        raise ValueError("The number of document titles must match the number of texts.")
    formatted = [_format_document(text, title) for text, title in zip(texts, titles)]
    return _embed_formatted_contents(formatted)


def embed_query(question: str) -> np.ndarray:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")
    vectors = _embed_formatted_contents([_format_query(question.strip())])
    return vectors
