"""Create clause-aware chunks while keeping each extracted table intact."""

import json
import re
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
INPUT_FILE = DATA_DIR / "document_chunks.json"
OUTPUT_FILE = DATA_DIR / "final_chunks.json"

MAX_WORDS = 450
OVERLAP_WORDS = 60


def count_words(text: str) -> int:
    return len(text.split())


def _flush_prose(lines: list[str], blocks: list[str]) -> None:
    if lines:
        block = "\n".join(lines).strip()
        if block:
            blocks.append(block)
        lines.clear()


def split_into_blocks(text: str) -> list[str]:
    """Separate prose paragraphs, numbered clauses, and Markdown tables.

    The document processor retains paragraph breaks. Numbered clause starts are
    also boundaries, so wrapped clause text stays together but adjacent clauses
    are not accidentally packed into one oversized block.
    """
    blocks: list[str] = []
    prose_lines: list[str] = []
    table_lines: list[str] = []

    def flush_table() -> None:
        if table_lines:
            blocks.append("\n".join(table_lines).strip())
            table_lines.clear()

    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            if table_lines:
                flush_table()
            else:
                _flush_prose(prose_lines, blocks)
            continue

        if line.startswith("|"):
            _flush_prose(prose_lines, blocks)
            table_lines.append(line)
            continue

        if table_lines:
            flush_table()

        # A new numbered heading/clause starts a new evidence block.
        if re.match(r"^\d{1,2}(?:\.\d{1,2})?\s+\S", line) and prose_lines:
            _flush_prose(prose_lines, blocks)

        prose_lines.append(line)

    flush_table()
    _flush_prose(prose_lines, blocks)
    return blocks


def _split_oversized_prose(block: str, max_words: int) -> list[str]:
    """Split long prose at sentence boundaries, then by words as a last resort."""
    if count_words(block) <= max_words:
        return [block]

    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", block)
    segments: list[str] = []
    current: list[str] = []
    current_count = 0

    def flush() -> None:
        nonlocal current, current_count
        if current:
            segments.append(" ".join(current).strip())
        current = []
        current_count = 0

    for sentence in sentences:
        sentence_words = sentence.split()
        if not sentence_words:
            continue
        if len(sentence_words) > max_words:
            flush()
            for start in range(0, len(sentence_words), max_words):
                segments.append(" ".join(sentence_words[start:start + max_words]))
            continue
        if current and current_count + len(sentence_words) > max_words:
            flush()
        current.append(sentence)
        current_count += len(sentence_words)

    flush()
    return segments


def _overlap_from_blocks(blocks: list[str], word_limit: int) -> str:
    """Take trailing words from recent prose blocks only; never split a table."""
    collected: list[str] = []
    count = 0
    for block in reversed(blocks):
        if block.lstrip().startswith("|"):
            continue
        words = block.split()
        if not words:
            continue
        remaining = word_limit - count
        if remaining <= 0:
            break
        selected = words[-remaining:]
        collected.insert(0, " ".join(selected))
        count += len(selected)
        if count >= word_limit:
            break
    return "\n\n".join(collected)


def create_chunks(page_data: dict) -> list[str]:
    content = page_data.get("content") or page_data.get("text") or ""
    blocks = split_into_blocks(content)

    # Split oversized prose clauses into sentence-sized pieces. Markdown tables
    # remain atomic even when one table has more than MAX_WORDS words.
    prepared_blocks: list[str] = []
    for block in blocks:
        if block.lstrip().startswith("|"):
            prepared_blocks.append(block)
        else:
            prepared_blocks.extend(_split_oversized_prose(block, MAX_WORDS))

    chunks: list[str] = []
    current_blocks: list[str] = []
    current_words = 0

    def flush_current() -> None:
        nonlocal current_blocks, current_words
        if current_blocks:
            chunks.append("\n\n".join(current_blocks).strip())
        current_blocks = []
        current_words = 0

    for block in prepared_blocks:
        is_table = block.lstrip().startswith("|")
        block_words = count_words(block)

        if is_table:
            # A table is its own chunk. It cannot be split or obscured by overlap.
            flush_current()
            chunks.append(block.strip())
            continue

        if current_blocks and current_words + block_words > MAX_WORDS:
            previous_blocks = current_blocks[:]
            flush_current()
            overlap = _overlap_from_blocks(previous_blocks, OVERLAP_WORDS)
            if overlap:
                current_blocks = [overlap]
                current_words = count_words(overlap)

        current_blocks.append(block)
        current_words += block_words

    flush_current()
    return [chunk for chunk in chunks if chunk.strip()]


def process_all_chunks() -> list[dict]:
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}. Run document_processor.py first.")

    with INPUT_FILE.open("r", encoding="utf-8-sig") as file:
        pages = json.load(file)
    if not isinstance(pages, list) or not pages:
        raise ValueError("document_chunks.json must contain a non-empty list of pages.")

    final_chunks = []
    seen_ids = set()
    for page in pages:
        for chunk_number, chunk_text in enumerate(create_chunks(page), start=1):
            chunk_id = f"{Path(page['document']).stem}_page_{page['page']}_chunk_{chunk_number}"
            if chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk ID generated: {chunk_id}")
            seen_ids.add(chunk_id)
            final_chunks.append({
                "chunk_id": chunk_id,
                "document": page["document"],
                "document_date": page.get("document_date"),
                "page": int(page["page"]),
                "text": chunk_text
            })

    if not final_chunks:
        raise ValueError("Chunking produced no text chunks.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(final_chunks, file, indent=2, ensure_ascii=False)

    oversized_tables = [
        chunk for chunk in final_chunks
        if chunk["text"].lstrip().startswith("|") and count_words(chunk["text"]) > MAX_WORDS
    ]

    print("\nCHUNKING COMPLETED")
    print(f"Source pages: {len(pages)}")
    print(f"Final chunks: {len(final_chunks)}")
    print(f"Oversized intact tables: {len(oversized_tables)}")
    print(f"Output: {OUTPUT_FILE}")
    return final_chunks


if __name__ == "__main__":
    process_all_chunks()
