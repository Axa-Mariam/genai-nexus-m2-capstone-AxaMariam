# NFIT Student Help Desk – RAG System

## 1. Project Overview

The NFIT Student Help Desk is a Retrieval-Augmented Generation (RAG) application designed to answer student queries using official institute documents.

The system retrieves relevant information from the supplied academic regulations, examination circulars, attendance circulars, and fee policies. It uses Google Gemini to generate answers grounded in retrieved document content.

The application is designed to provide reliable answers, cite supporting sources, and avoid generating unsupported information.

## 2. Key Features

- PDF document processing and text extraction.
- Clause-aware document chunking.
- Table-aware chunking to preserve structured information.
- Google Gemini embeddings for semantic representation.
- FAISS vector indexing for similarity search.
- Hybrid retrieval combining semantic similarity and keyword matching.
- Clause matching to improve retrieval relevance.
- Gemini-based answer generation.
- Source citations containing document filenames and page numbers.
- Explicit handling of unsupported questions.
- Refusal of requests to modify institute records.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.10+ |
| Embeddings | Google Gemini Embedding 2 |
| Answer generation | Google Gemini |
| Vector database/index | FAISS |
| Numerical processing | NumPy |
| PDF extraction | PyMuPDF, pdfplumber |
| Environment configuration | python-dotenv |

## 4. Project Structure

```text
genai-nexus-m2-capstone-AxaMariam/
│
├── data/
│   ├── documents/
│   ├── questions/
│   └── processed/
│
├── eval/
│   ├── test_set.json
│   ├── score.py
│   ├── evaluate.py
│   └── experiments.md
│
├── helpdesk/
│   ├── document_processor.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retrieval.py
│   ├── answer_generator.py
│   └── pipeline.py
│
├── ask.py
├── run_questions.py
├── requirements.txt
├── .env.example
└── README.md
```

## 5. Processing Pipeline

1. **Document ingestion:** Reads the supplied PDF documents.
2. **Text extraction:** Extracts document text and relevant tables.
3. **Chunking:** Splits content into manageable, context-aware chunks while preserving clauses and tables.
4. **Embedding generation:** Generates vector embeddings using Google Gemini.
5. **Vector indexing:** Stores embeddings in a FAISS index.
6. **Retrieval:** Combines semantic similarity, keyword relevance, and clause matching.
7. **Answer generation:** Uses Gemini to generate answers grounded in retrieved evidence.
8. **Source validation:** Checks evidence references and returns document and page citations.

## 6. Installation

Clone the repository:

```powershell
git clone <repository-url>
cd genai-nexus-m2-capstone-AxaMariam
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Create a `.env` file using `.env.example` and configure the required Gemini API settings.

Do not commit API keys or other credentials.

## 7. Build the Document Index

Run the document-processing and indexing stages in the order implemented by the project:

```powershell
python -m helpdesk.document_processor
python -m helpdesk.chunking
python -m helpdesk.vector_store
```

The processed chunks, embeddings, and FAISS index are stored under `data/processed/`.

## 8. Ask Questions

Run the help desk interface:

```powershell
python ask.py "What is the minimum attendance requirement?"
```

The system returns an answer with supporting document references when evidence is available.

## 9. Evaluation

The project includes a ten-question evaluation set and a scoring script.

Run the evaluation:

```powershell
python run_questions.py eval\test_set.json eval\results_final.json
python eval\score.py eval\test_set.json eval\results_final.json
```

The evaluation checks answer correctness, source correctness, and appropriate refusal or unsupported-answer behaviour.

Retrieval experiments and the end-to-end evaluation are documented separately in `eval/experiments.md`.

## 10. Safety and Reliability

The system follows these principles:

- Answers must be grounded in the supplied documents.
- Unsupported information must not be invented.
- Relevant document filenames and page numbers should be cited.
- Requests to modify institute records must be refused.
- Individual discretionary decisions must not be predicted.
- Newer circulars take precedence only when they explicitly update or replace an earlier provision.

## 11. Conclusion

The NFIT Student Help Desk demonstrates a document-grounded RAG workflow combining PDF processing, semantic retrieval, hybrid ranking, vector search, and LLM-based answer generation.

The implementation emphasizes traceable answers, reliable source references, and controlled responses to unsupported requests.