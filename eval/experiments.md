# Retrieval experiment log

The capstone requires a before-and-after accuracy comparison on the same ten sample questions. No numeric score is inserted here because the supplied ZIP contained a previous `eval/results.json` without run provenance, and the Gemini-backed code cannot be executed without the user's private API key. Enter actual results after running both versions locally; do not guess or reuse an unverified score.

## Experiment 1 - table-safe clause-aware chunking and hybrid search

**Question set:** `eval/test_set.json` (S01-S10)  
**Scoring:** the unchanged data-pack `eval/score.py`  
**Baseline:** original code from the uploaded `files.txt` bundle.  
**Modified version:** corrected document extraction, table-safe chunking, clause-aware hybrid retrieval, and stale-index fingerprint validation.

| Metric | Baseline | Modified |
|---|---:|---:|
| Correct answers (30) | Run locally | Run locally |
| Right sources (10) | Run locally | Run locally |
| Knows when to say no (10) | Run locally | Run locally |
| Total (50) | Run locally | Run locally |

**Run procedure**

1. Preserve a copy of the original version in a separate local folder or Git commit.
2. For the baseline, run ingestion, chunking, vector-store creation, `run_questions.py`, and `score.py`; save the result JSON and exact terminal score.
3. Replace the code with the modified version, remove only the generated vector artifacts (`embeddings.npy`, `faiss_index.bin`, and `chunk_manifest.json`) in `data/processed/`, then rebuild the vector store. When switching from Sentence Transformers to Gemini Embedding 2, the embedding matrix and FAISS index must be regenerated because vectors from different embedding models are not compatible.
4. Run the identical question file and scorer; record the exact terminal scores above.
5. Compare the total and each component. Keep a change only when it improves the measured score without weakening the unknown/refusal behavior.

**Why this change was tested:** the uploaded original chunker produced only six chunks for six pages because it removed paragraph separators before chunking. The uploaded table fallback also classified prose-only PDF pages as giant tables. The modified pipeline uses the default line/rectangle table extractor, preserves paragraph breaks, splits long prose at sentences/clauses, keeps each actual table whole, and uses a hybrid search with exact clause-number matching. It also removes blanket circular boosts because those could suppress unchanged clauses.

**Status:** experiment code is prepared; scores must be filled from an actual local Gemini run.


## Embedding provider migration note

The current implementation uses Google Gemini Embedding 2 (`gemini-embedding-2`) with 768-dimensional vectors and no Hugging Face dependency. This removes the unauthenticated HF Hub model-download warning. It does not remove Gemini API quotas: both document indexing and query embedding use the configured Gemini API key. Record the actual evaluation score after running the updated version locally; no score is claimed here.
