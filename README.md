# NFIT Student Help Desk (RAG)

A terminal-based Retrieval-Augmented Generation (RAG) help desk for the four supplied Northfield Institute of Technology (NFIT) PDFs. NFIT and its policies are fictional; answers must come only from the supplied data pack.

## Capstone contract

The public entry point is `ask(question)` in `helpdesk/pipeline.py`. It returns exactly these fields:

```json
{
  "answer": "the reply, in plain words",
  "sources": [{"doc": "nfit_fee_and_refund_policy_2026-27.pdf", "page": 1}],
  "dont_know": false
}
```

PDF page numbers start at 1. Unsupported questions and individual approval predictions are declined. The assistant does not change or submit student records. No NFIT fee, rule, deadline, or contact detail is hard-coded as an answer.

## Requirements

- Python 3.10 or later
- A free Gemini API key stored only in the local `.env` file
- The four source PDFs in `data/documents/`
- Internet access to install packages and call the Gemini API for both embeddings and answer generation

## Project setup (Command Prompt / CMD)

Run these commands from the project root:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if not exist .env copy .env.example .env
```

Open `.env` and set your own key:

```text
GEMINI_API_KEY=your_real_key_here
GEMINI_MODEL=gemini-3.8-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
GEMINI_EMBEDDING_DIMENSION=768
```

Never put the real key in source code, README, screenshots, Git commits, or the public repository. `.gitignore` excludes `.env`, `.venv/`, and `data/`.

## Source documents

Place these exact original PDF files in `data/documents/`:

- `nfit_academic_regulations_r2024.pdf`
- `nfit_fee_and_refund_policy_2026-27.pdf`
- `circular_AC-07-2026_attendance.pdf`
- `circular_EX-03-2026_examinations.pdf`

The `data/` directory is local and is excluded from Git as required by the brief. Do not retype policy facts into the code or prompts.

## Build the RAG index

Run each stage from the project root, in this order:

```cmd
python -m helpdesk.document_processor
python -m helpdesk.chunking
python -m helpdesk.vector_store
```

The ingestion step keeps document names, dates, PDF page numbers, and real extracted tables. Table extraction deliberately does not apply pdfplumber's text-only fallback to prose-only pages, because that fallback misclassifies ordinary paragraph lines as tables in these PDFs. Chunking creates clause-aware text chunks, retains each Markdown table as one intact chunk, and adds a manifest fingerprint. Retrieval rejects a missing or stale manifest/index instead of silently mixing an old FAISS index with new chunks.

The vector store uses Google Gemini Embedding 2 through the same `GEMINI_API_KEY` used for answer generation. No Hugging Face account, HF_TOKEN, sentence-transformers package, or local embedding-model download is required. Gemini Embedding 2 returns one embedding for each separate `Content` object; the implementation uses that behavior so each chunk gets its own FAISS vector. It formats document inputs as `title: ... | text: ...` and question inputs with the documented `task: question answering | query: ...` prefix. The configured vector size is 768. The first build and each new query call the Gemini API, so Gemini API quotas and availability still apply.

## Ask one question

```cmd
python ask.py "What does clause 4.3 say?"
```

## Run the official ten-question test set

`eval/test_set.json` is the test set copied from the supplied sample questions. Generate results and score them with the scoring script:

```cmd
python run_questions.py eval/test_set.json eval/results.json
python eval/score.py eval/test_set.json eval/results.json
```

Or use the evaluation wrapper:

```cmd
python eval/evaluate.py eval/test_set.json eval/results.json
```

`eval/score.py` is copied unchanged from the scoring code in the uploaded bundle. Do not modify its scoring criteria.

## Switching from the old Hugging Face index

If you are updating an existing checkout that previously built `embeddings.npy`, `faiss_index.bin`, and `chunk_manifest.json` with Sentence Transformers, those vectors cannot be reused with Gemini. Keep `final_chunks.json`, but delete only these three generated files from `data/processed/` before rebuilding the vector store. The new Gemini index writes a new manifest identifying the provider, model, dimension, and chunk fingerprint. Do not delete or modify any original PDF.

From CMD, after activating `.venv`, run:

```cmd
del data\processed\embeddings.npy
del data\processed\faiss_index.bin
del data\processed\chunk_manifest.json
python -m helpdesk.vector_store
```

The vector-store build uses Gemini API quota. If it returns a quota or rate-limit error, wait for the quota window to reset or check the Gemini API limits for your project; an HF token will not resolve a Gemini quota error.

## Required experiment

The capstone requires at least one measured before-and-after experiment in `eval/experiments.md`. Do not fill in guessed scores. Run the baseline and modified version against the same ten questions, then record the exact scorer output and keep a change only if the measured result improves. The supplied archive did not include the original data-pack README as a separate file; the official brief and question/scoring files were included and checked.

## Important source-precedence rule

The application checks precedence language in the retrieved documents. A newer circular is applied only to provisions it expressly identifies as replaced or amended and from the effective date stated in that source. Retrieval does not apply a blanket score boost to newer circulars, and it does not infer that an entire older document has been superseded.

## Submission and Git safety

- Keep your API key only in `.env`; do not commit it.
- Keep the local `data/` directory out of Git.
- Commit your work in stages from your own GitHub account, as the brief requires.
- Be prepared to explain document extraction, table-safe chunking, semantic/keyword retrieval, clause matching, source precedence, evidence validation, and evaluation in the viva.
