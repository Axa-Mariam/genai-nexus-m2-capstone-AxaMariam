"""Extract page-aware text and real tables from the four NFIT PDFs."""

import json
import re
from pathlib import Path
from typing import Any

import fitz
import pdfplumber


BASE_DIR = Path(__file__).resolve().parent.parent
DOCUMENT_DIR = BASE_DIR / "data" / "documents"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "document_chunks.json"

EXPECTED_DOCUMENTS = [
    "nfit_academic_regulations_r2024.pdf",
    "nfit_fee_and_refund_policy_2026-27.pdf",
    "circular_AC-07-2026_attendance.pdf",
    "circular_EX-03-2026_examinations.pdf"
]


def clean_text(text: str) -> str:
    """Normalize spaces while retaining blank lines that separate paragraphs."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines = []
    previous_blank = False

    for raw_line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            if cleaned_lines and not previous_blank:
                cleaned_lines.append("")
            previous_blank = True
            continue
        cleaned_lines.append(line)
        previous_blank = False

    return "\n".join(cleaned_lines).strip()


def extract_document_date(text: str) -> str | None:
    patterns = [
        r"Date:\s*(\d{1,2}\s+[A-Za-z]+\s+\d{4})",
        r"Issued on\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})",
        r"Approved by the Academic Council on\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})"
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def table_to_markdown(table: list[list[Any]]) -> str:
    """Convert an extracted rectangular table to Markdown without dropping rows."""
    if not table or len(table) < 2:
        return ""

    rows = []
    for row in table:
        cells = [re.sub(r"\s+", " ", str(cell or "")).strip() for cell in row]
        rows.append(cells)

    column_count = max((len(row) for row in rows), default=0)
    if column_count < 2:
        return ""
    rows = [row + [""] * (column_count - len(row)) for row in rows]

    header = rows[0]
    separator = ["---"] * column_count
    output = ["| " + " | ".join(header) + " |", "| " + " | ".join(separator) + " |"]
    output.extend("| " + " | ".join(row) + " |" for row in rows[1:])
    return "\n".join(output)


def extract_page_tables(pdf_path: Path) -> list[list[str]]:
    """Extract actual vector tables; do not use text-strategy fallback on prose pages.

    The supplied circular PDFs contain ordinary paragraphs, not tables. pdfplumber's
    text-strategy fallback can misclassify every line of those pages as table cells.
    Default line/rectangle-based extraction correctly identifies the actual tables
    in the supplied academic-regulations and fee-policy PDFs.
    """
    page_tables: list[list[str]] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            markdown_tables = []
            for table in page.extract_tables() or []:
                markdown = table_to_markdown(table)
                if markdown:
                    markdown_tables.append(markdown)
            page_tables.append(markdown_tables)
    return page_tables


def process_pdf(pdf_path: Path) -> list[dict[str, Any]]:
    print(f"\nProcessing: {pdf_path.name}")
    page_tables = extract_page_tables(pdf_path)
    output_chunks = []

    with fitz.open(pdf_path) as pdf_document:
        if len(page_tables) != pdf_document.page_count:
            raise ValueError(
                f"Page count mismatch for {pdf_path.name}: "
                f"PyMuPDF={pdf_document.page_count}, pdfplumber={len(page_tables)}"
            )

        full_text = "\n".join(page.get_text("text", sort=True) for page in pdf_document)
        document_date = extract_document_date(full_text)

        for page_index, page in enumerate(pdf_document):
            page_number = page_index + 1
            cleaned_text = clean_text(page.get_text("text", sort=True))
            tables = page_tables[page_index]
            if not cleaned_text and not tables:
                raise ValueError(f"No extractable text or tables on {pdf_path.name}, page {page_number}.")

            # Keep the page's original text and add structured table rows. This makes
            # the table readable by retrieval while retaining the original extraction.
            content_parts = [cleaned_text] if cleaned_text else []
            if tables:
                content_parts.append("\n\n".join(tables))
            content = "\n\n".join(content_parts)

            output_chunks.append({
                "chunk_id": f"{pdf_path.stem}_page_{page_number}",
                "document": pdf_path.name,
                "document_date": document_date,
                "page": page_number,
                "text": cleaned_text,
                "tables": tables,
                "content": content
            })
            print(
                f"  Page {page_number}: {len(cleaned_text)} text characters, "
                f"{len(tables)} structured tables"
            )

    return output_chunks


def ingest_documents() -> list[dict[str, Any]]:
    if not DOCUMENT_DIR.is_dir():
        raise FileNotFoundError(f"Document folder not found: {DOCUMENT_DIR}")

    missing = [name for name in EXPECTED_DOCUMENTS if not (DOCUMENT_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing required NFIT PDFs: " + ", ".join(missing))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_pages = []
    for name in EXPECTED_DOCUMENTS:
        all_pages.extend(process_pdf(DOCUMENT_DIR / name))

    expected_page_total = 6
    if len(all_pages) != expected_page_total:
        raise ValueError(
            f"Expected {expected_page_total} PDF pages from the supplied pack, "
            f"but extracted {len(all_pages)}. Check that the original PDFs are present."
        )

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(all_pages, file, indent=2, ensure_ascii=False)

    print("\nDOCUMENT INGESTION COMPLETED")
    print(f"Documents: {len(EXPECTED_DOCUMENTS)}")
    print(f"Pages: {len(all_pages)}")
    print(f"Output: {OUTPUT_FILE}")
    return all_pages


if __name__ == "__main__":
    ingest_documents()
