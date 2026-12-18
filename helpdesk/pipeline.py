"""Public ask(question) entry point for the NFIT help desk."""

from helpdesk.answer_generator import generate_answer, is_record_change_request
from helpdesk.retrieval import retrieve_documents


def _unknown(answer: str = "I don't know based on the provided documents.") -> dict:
    return {"answer": answer, "sources": [], "dont_know": True}


def ask(question: str) -> dict:
    """Answer one student question using only the four ingested NFIT PDFs.

    Return contract:
        {"answer": str, "sources": [{"doc": str, "page": int}], "dont_know": bool}
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please enter a non-empty question.")

    if is_record_change_request(question):
        return _unknown(
            "I can provide information from the supplied NFIT documents, but I cannot "
            "change or submit institutional records or requests."
        )

    retrieved_chunks = retrieve_documents(question.strip(), top_k=6)
    if not retrieved_chunks:
        return _unknown()

    generated = generate_answer(question.strip(), retrieved_chunks)
    if not isinstance(generated, dict):
        raise ValueError("Answer generator returned an invalid result.")
    if generated.get("dont_know") is True:
        return _unknown(generated.get("answer") or "I don't know based on the provided documents.")
    if generated.get("dont_know") is not False:
        raise ValueError("Answer generator must return a boolean dont_know value.")

    available_chunks = {chunk["chunk_id"]: chunk for chunk in retrieved_chunks}
    evidence_ids = generated.get("evidence_chunk_ids")
    if not isinstance(evidence_ids, list) or not evidence_ids:
        return _unknown()

    selected_chunks = []
    for evidence_id in dict.fromkeys(evidence_ids):
        chunk = available_chunks.get(evidence_id)
        if chunk is None:
            # A source ID outside the retrieved context is not acceptable evidence.
            return _unknown()
        selected_chunks.append(chunk)

    sources = []
    seen_sources = set()
    for chunk in selected_chunks:
        source = {"doc": chunk["document"], "page": int(chunk["page"])}
        key = (source["doc"], source["page"])
        if key not in seen_sources:
            sources.append(source)
            seen_sources.add(key)

    return {
        "answer": generated["answer"].strip(),
        "sources": sources,
        "dont_know": False
    }
