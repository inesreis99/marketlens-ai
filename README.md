# MarketLens AI

A local research intelligence workspace for querying campaign reports, market research and consumer insights with retrieval-augmented generation (RAG). Upload a text-based PDF, ask a question, and inspect the supporting document passages and page numbers.

## Features

- PDF text extraction and page-aware chunking.
- MiniLM semantic embeddings and cosine similarity search over an in-memory NumPy index.
- Local FLAN-T5 answer generation with retrieved context and evidence inspection.
- Responsive marketing-focused Flask dashboard with sample report, progress messages, validation and document removal.
- No paid inference API or API key. Model downloads require internet on first use; subsequent cached inference is local.

## Architecture

```mermaid
flowchart LR
    A[PDF upload] --> B[PDF extraction]
    B --> C[LangChain text splitter]
    C --> D[MiniLM embeddings]
    D --> E[NumPy vector index]
    Q[Question] --> F[Query embedding]
    F --> E
    E --> G[Relevant passages]
    G --> H[FLAN-T5]
    Q --> H
    H --> I[Generated answer]
    G --> J[Page-level evidence]
```

**Stack:** Python, Flask, Hugging Face Transformers, PyTorch, LangChain text splitters, NumPy, pypdf, HTML, CSS, JavaScript.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python server.py
```

Open http://127.0.0.1:5002. Choose a PDF or load the included fictional Aurora campaign report. Ask e.g. “What was the total campaign budget?” or “Which channel had the highest return on ad spend?” First indexing and first answer may need to download the respective models. CPU inference avoids GPU compatibility requirements.

## Tests

```bash
python -m unittest -v test_marketlens
```

Tests exercise PDF extraction, similarity ranking and HTTP validation with simulated embeddings/generation. They do not measure live model quality.

## Limitations

This is a single-user local prototype. One document at a time is held in server memory, cleared when removed or when the process exits. No OCR for scanned PDFs, no persistent vector database, no multi-user authentication, and no conversational memory. The small generative model may miss facts or hallucinate; retrieval similarity is not answer confidence. Source passages should be checked. The context is restricted to 512 model tokens. The similarity cutoff is a heuristic, not a calibrated relevance measure. Upload only documents you are authorized to process.

## Model and project attribution

- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [FLAN-T5-small](https://huggingface.co/google/flan-t5-small)

This independent local reimplementation builds on concepts practiced in the IBM Skills Network guided RAG and LangChain project. It replaces the lab's Watson/Chroma/Gradio pipeline with local Transformers, NumPy retrieval and a Flask interface. The included Aurora report is synthetic demonstration data, not a real campaign. Model weights are not included in this repository.
