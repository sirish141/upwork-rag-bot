# Upwork API Technical Support RAG Bot

## Overview

This project builds a **Retrieval-Augmented Generation (RAG) chatbot** that provides technical support for the Upwork API. It ingests Upwork API documentation from a PDF, stores semantically chunked embeddings in ChromaDB, retrieves the most relevant chunks for each developer question, and generates grounded answers using DeepInfra's hosted LLM API.

**Key capabilities:**

- **PDF ingestion** — Extracts text from the Upwork API documentation PDF, validates content, and splits it into searchable chunks.
- **Semantic search** — Uses `sentence-transformers/all-MiniLM-L6-v2` embeddings with ChromaDB to retrieve the top 3 most relevant documentation chunks for any question.
- **Grounded answers** — A carefully designed system prompt ensures the LLM answers *only* from retrieved context, preventing hallucination.
- **Source evidence** — Every answer displays the exact documentation snippets used as evidence, so developers can verify accuracy.
- **Latency tracking** — Response latency is measured and displayed to provide transparency into API performance.

---

## Architecture

### RAG Pipeline Flow

```
User Question
    │
    ▼
Semantic Retriever (k=3)
    │
    ▼
Top 3 ChromaDB Chunks
    │
    ▼
Grounded Prompt Builder
    │
    ▼
DeepInfra LLM (Meta-Llama-3.1-8B-Instruct-Turbo)
    │
    ▼
Answer + Source Snippets + Latency
```

### Module Responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | Centralizes environment-variable loading into a typed, frozen `Settings` dataclass. Validates API credentials when required and resolves filesystem paths relative to the project root. |
| `ingest.py` | Loads the PDF with `pypdf`, extracts text page-by-page, validates extraction quality, chunks the text, and persists embeddings to ChromaDB. Fails fast on missing or image-only PDFs. |
| `utils/chunking.py` | Wraps LangChain's `RecursiveCharacterTextSplitter` with `chunk_size=500` and `chunk_overlap=50`. Validates that all produced chunks contain non-empty content. |
| `utils/prompts.py` | Defines the system prompt with an explicit hallucination guard and a mandatory fallback response. Builds OpenAI-compatible chat messages from retrieved context and the user question. |
| `rag.py` | Creates and loads the ChromaDB vector store, manages the `sentence-transformers/all-MiniLM-L6-v2` embedding function with normalized embeddings, and performs semantic retrieval with `k=3`. |
| `llm.py` | Sends chat completion requests to DeepInfra's OpenAI-compatible API using `requests`. Extracts and validates the assistant response from the JSON payload. |
| `app.py` | Streamlit UI providing a question input form, generated answer display, expandable source evidence panels (Source 1/2/3), and latency measurement. Caches the vector store with `st.cache_resource`. |

---

## Installation

```bash
cd upwork-rag-bot
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

> **Note:** Python 3.9 or later is recommended. The `sentence-transformers` model will be downloaded automatically on first use.

---

## Environment Setup

1. Copy the example environment file:

```bash
cp .env.example .env
```

2. Open `.env` and add your DeepInfra API key:

```bash
# Edit .env and add your DeepInfra API key
```

The `.env.example` file contains the following defaults:

```env
API_KEY=
API_URL=https://api.deepinfra.com/v1/openai/chat/completions
MODEL_NAME=meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo
DOCUMENT_PATH=data/upwork_api_reference.pdf
CHROMA_DB_PATH=chroma_db
```

> **Security:** No credentials are stored in the repository. The `.env` file is listed in `.gitignore` to prevent accidental commits of API keys or other secrets.

---

## Running Ingestion

1. Place the Upwork API documentation PDF at `data/upwork_api_reference.pdf`.

2. Run the ingestion script:

```bash
python ingest.py
```

3. The script will output diagnostic information:

```
Total character count: 45230
                                          
Sample text preview:
[Page 1]
Upwork API Reference Documentation...

Created 94 chunks.
Persisted ChromaDB at: /path/to/upwork-rag-bot/chroma_db
```

**What happens during ingestion:**

- The PDF is loaded and validated (must exist and be a `.pdf` file).
- Text is extracted page-by-page using `pypdf`. Image-only pages are skipped.
- A sanity check verifies the extracted text meets a minimum character threshold (500 characters).
- A sample preview of the first 800 characters is printed for quick visual verification.
- The text is split into chunks using `RecursiveCharacterTextSplitter`.
- Each chunk is embedded and persisted to the ChromaDB vector store.
- The total chunk count and persistence path are printed on completion.

---

## Building Vector Store

Ingestion **automatically builds and persists** the ChromaDB vector store. There is no separate build step — running `python ingest.py` handles the entire pipeline from PDF extraction through embedding persistence.

**Key behaviors:**

- **Re-running `python ingest.py` rebuilds the store from scratch.** The script deletes the existing ChromaDB collection before creating a new one. This ensures the vector store always reflects the current PDF content.
- **The store is saved at the path specified by `CHROMA_DB_PATH`** in your `.env` file (default: `chroma_db/` in the project root).
- **The vector store persists across sessions.** Once built, the Streamlit app loads the existing store without re-running ingestion.

---

## Launching Streamlit

Start the chatbot interface:

```bash
streamlit run app.py
```

### UI Components

| Component | Description |
|---|---|
| **Question Input** | A text area where developers enter questions about the Upwork API documentation. |
| **Ask Button** | Submits the question and triggers the retrieval + generation pipeline. |
| **Generated Answer** | Displays the LLM's grounded response, generated exclusively from retrieved documentation chunks. |
| **Source Expanders** | Three expandable panels (Source 1, Source 2, Source 3) showing the exact documentation snippets used as evidence. Each expander includes the source filename and start index. |
| **Latency Display** | Shows the LLM API response time in seconds, isolated from retrieval and rendering time. |

---

## Sample Questions

Use these evaluation questions to test the chatbot's retrieval accuracy and grounding behavior:

1. **What is the specific request-per-second rate limit for the Upwork API, and is it enforced per Key or per IP?**

2. **How long is an OAuth access token valid for?**

3. **Can I use a Client Credentials Grant to access a user's private contract details?**

These questions test different aspects of the RAG pipeline: factual recall with specifics, straightforward lookup, and reasoning about authorization scope boundaries.

---

## How Chunk Overlap Works

Chunk overlap is critical for preserving context in technical documentation where important information frequently spans chunk boundaries.

### The Problem: Without Overlap

When text is split into fixed-size chunks with no overlap, meaning can be fragmented:

```
Chunk 1: "...The OAuth access token is valid"
Chunk 2: "for 24 hours after issuance..."
```

A question about token validity might retrieve Chunk 1 (which mentions "OAuth access token" and "valid") but miss the actual answer ("24 hours") because it landed in a separate chunk. The retriever finds *related* text but not the *complete* answer.

### The Solution: With Overlap (50 Characters)

With `chunk_overlap=50`, Chunk 2 starts with the last 50 characters from Chunk 1's end:

```
Chunk 1: "...The OAuth access token is valid"
Chunk 2: "access token is valid for 24 hours after issuance..."
```

Now Chunk 2 contains both the subject ("access token is valid") and the answer ("for 24 hours"), making it self-sufficient for retrieval.

### Why This Matters for API Documentation

Technical documentation is especially vulnerable to boundary fragmentation because:

- **Parameter descriptions** often span multiple lines with type, constraints, and examples.
- **OAuth flows** are described across sequential steps that reference previous steps.
- **Rate limit policies** combine numeric thresholds with enforcement scope in adjacent sentences.
- **Code examples** pair with explanatory text that gives them meaning.

The `RecursiveCharacterTextSplitter` with `chunk_overlap=50` ensures that cross-boundary context is preserved, improving retrieval accuracy without significantly increasing storage or computation.

---

## Troubleshooting

| Symptom | Cause | Solution |
|---|---|---|
| `FileNotFoundError: PDF not found` | The documentation PDF is not at the expected path. | Verify `DOCUMENT_PATH` in `.env` points to the correct file. Default: `data/upwork_api_reference.pdf`. |
| `No extractable text found` | The PDF is scanned or image-only — `pypdf` cannot extract text from rasterized pages. | Replace with a text-based PDF, or preprocess with an OCR tool (e.g., `ocrmypdf`). |
| `ChromaDB path does not exist` | The vector store has not been built yet. | Run `python ingest.py` to build and persist the ChromaDB store. |
| `API_KEY is missing` | The DeepInfra API key is not set in the environment. | Add your API key to the `.env` file: `API_KEY=your_key_here`. |
| Slow first run | The `sentence-transformers/all-MiniLM-L6-v2` model downloads on first use (~80 MB). | This is a one-time download. Subsequent runs use the cached model. |
| Empty or irrelevant answers | The vector store may be stale or the PDF quality is poor. | Re-run `python ingest.py` to rebuild the vector store. Verify the PDF contains text-based (not scanned) content. |
| `ModuleNotFoundError` or import errors | Dependencies are not installed or version mismatches exist. | Run `pip install -r requirements.txt` to install all dependencies with pinned versions. |

---

## Future Improvements

- **Automated retrieval evaluation metrics** — Implement MRR (Mean Reciprocal Rank) and recall@k to quantitatively measure retrieval quality across a benchmark question set.
- **Reranking with cross-encoder** — Add a cross-encoder reranking step after initial retrieval to improve precision on ambiguous queries.
- **Source page numbers from richer PDF metadata** — Extract and display page numbers alongside source snippets using enhanced PDF parsing metadata.
- **Conversation memory with grounding policy preserved** — Support multi-turn conversations while maintaining the hallucination prevention guardrails.
- **Multi-document support** — Extend ingestion to handle multiple PDFs (e.g., API reference + developer guides + changelog) in a single vector store.
- **Streaming LLM responses** — Stream tokens from DeepInfra as they are generated for faster perceived response time and better UX.
- **Docker containerization** — Package the application in a Docker container for consistent deployment across environments.

---

## Project Structure

```
upwork-rag-bot/
├── app.py                  # Streamlit chatbot interface
├── ingest.py               # PDF extraction, chunking, and embedding pipeline
├── rag.py                  # Embeddings, ChromaDB CRUD, and semantic retrieval
├── llm.py                  # DeepInfra OpenAI-compatible API client
├── config.py               # Centralized settings from environment variables
├── requirements.txt        # Pinned Python dependencies
├── README.md               # Project documentation (this file)
├── Technical_Summary.md    # Technical summary and design rationale
├── .env.example            # Template for environment variables
├── .gitignore              # Git exclusion rules
├── data/
│   └── upwork_api_reference.pdf   # Upwork API documentation (not committed)
├── chroma_db/              # Persisted vector store (generated by ingest.py)
└── utils/
    ├── __init__.py          # Package marker
    ├── chunking.py          # RecursiveCharacterTextSplitter wrapper
    └── prompts.py           # System prompt and message construction
```

---

## Interview Preparation

This section covers the purpose, design rationale, and anticipated interview questions for each module in the project.

---

### `app.py` — Streamlit Chatbot Interface

**Why it exists:** Provides the user-facing interface that ties all backend modules together into a usable product. Developers enter questions and receive grounded answers with source evidence and latency data.

**How it works:** The Streamlit app renders a form with a text area for the question. On submission, it loads the cached vector store, retrieves relevant chunks via `retrieve_documents()`, builds chat messages with `build_messages()`, calls the LLM via `call_llm()`, and renders the answer, source expanders, and latency. The vector store is cached with `@st.cache_resource` to avoid reloading embeddings on every question.

**Key design choice:** The vector store is cached at the Streamlit resource level, not at the function level. This means the expensive embedding model load and ChromaDB connection happen once per session, regardless of how many questions a user asks.

**Interview Q: Why measure latency only around `call_llm()`?**

> The assignment asks for API response time, so latency isolates the hosted model's response time rather than mixing in retrieval time, prompt construction, and Streamlit rendering. This gives users an accurate measurement of the LLM inference cost and helps identify whether slow responses are caused by the model or the retrieval pipeline.

---

### `ingest.py` — PDF Extraction and Ingestion Pipeline

**Why it exists:** Converts a static PDF document into a searchable vector database. This is the critical data preparation step that determines retrieval quality downstream.

**How it works:** The script loads the PDF with `pypdf`, extracts text page-by-page (skipping image-only pages), runs a sanity check on the extracted text (minimum character count + sample preview), chunks the text using `RecursiveCharacterTextSplitter`, validates the chunks, and persists them to ChromaDB via `build_vector_store()`.

**Key design choice:** The script fails fast on missing or image-only PDFs with clear error messages. A sanity check prints the character count and a sample preview before proceeding to embedding, catching extraction problems early rather than silently producing a low-quality vector store.

**Interview Q: Why print a sample preview?**

> Quickly verifies that extraction captured real documentation text before generating embeddings. If the preview shows garbled text, encoding artifacts, or header/footer noise, the developer knows to investigate the PDF quality before wasting time on embedding and retrieval testing.

---

### `rag.py` — Embeddings, ChromaDB CRUD, and Retrieval

**Why it exists:** Owns the entire vector storage and retrieval lifecycle. All embedding creation, vector store management, and semantic search are centralized here, keeping other modules focused on their own responsibilities.

**How it works:** The module exposes three main functions: `create_embeddings()` creates a `HuggingFaceEmbeddings` instance with normalized embeddings, `build_vector_store()` embeds documents and persists them to ChromaDB (deleting any existing collection first), and `retrieve_documents()` performs semantic search with `k=3` and relevance scoring to return the top matching chunks.

**Key design choice:** `k=3` provides enough context for comprehensive answers without overloading the prompt window. Retrieving too many chunks dilutes signal with noise, while too few may miss relevant information. Three chunks strike the right balance for focused API documentation questions.

**Interview Q: Why normalize embeddings?**

> Normalized embeddings produce stable cosine similarity comparisons. Without normalization, vector magnitudes can vary based on text length and vocabulary, causing similarity scores to be unreliable. Normalization ensures that similarity depends only on directional alignment, not magnitude.

**Interview Q: Why use `similarity_search_with_relevance_scores`?**

> Relevance scoring allows filtering out low-relevance chunks that would cause the LLM to hallucinate. If the best available chunks are still poor matches for the question, the system can detect this and return the fallback response instead of forwarding irrelevant context to the LLM.

---

### `llm.py` — DeepInfra API Client

**Why it exists:** Isolates the external API call into a single module with clear error handling. If the LLM provider changes or the API format evolves, only this module needs updating.

**How it works:** The module sends a POST request to DeepInfra's OpenAI-compatible chat completion endpoint with the configured model, temperature, and chat messages. It validates the HTTP response, parses the JSON payload, and extracts the assistant's answer text. A 60-second timeout prevents the app from hanging on unresponsive API calls.

**Key design choice:** Uses `requests` directly instead of the OpenAI Python SDK. This aligns with the assignment's technology stack and keeps the dependency surface minimal. The raw HTTP approach also makes the API interaction fully transparent and debuggable.

**Interview Q: Why `temperature=0.2`?**

> Low temperature keeps responses deterministic and reduces creative variation. For technical support answers that must be factually grounded in documentation, we want the model to produce consistent, predictable responses rather than introducing randomness that could lead to plausible-sounding but inaccurate statements.

---

### `config.py` — Centralized Runtime Settings

**Why it exists:** Eliminates hardcoded values scattered across modules. Every configurable parameter — API credentials, model names, file paths, chunking parameters, retrieval settings — lives in one place with clear defaults and validation.

**How it works:** The `load_settings()` function reads from `.env` via `python-dotenv`, applies defaults for missing values, resolves filesystem paths relative to the project root, and returns a frozen `Settings` dataclass. The `require_api_credentials` parameter allows ingestion to run without an API key while answer generation enforces its presence.

**Key design choice:** The `Settings` dataclass is frozen (`frozen=True`), preventing accidental mutation after construction. API credentials are only required when `require_api_credentials=True`, so ingestion can run independently of the LLM provider.

**Interview Q: Why use environment variables instead of a config file?**

> Environment variables keep secrets out of source code, making the application portable across development, staging, and production environments. They integrate naturally with CI/CD pipelines, Docker, and cloud platforms. The `.env` file provides developer convenience while `.gitignore` prevents credential leaks.

---

### `utils/chunking.py` — Reusable Chunking Logic

**Why it exists:** Separates chunking configuration and validation from the ingestion orchestration, making the chunking logic independently testable and reusable.

**How it works:** Wraps LangChain's `RecursiveCharacterTextSplitter` with `chunk_size=500` and `chunk_overlap=50`. The splitter tries paragraph boundaries (`\n\n`) first, then sentence boundaries (`\n`, `. `), then falls back to character-level splits. Input validation prevents invalid settings (zero chunk size, negative overlap, overlap >= chunk size). A `validate_chunks()` function ensures no empty chunks were produced.

**Key design choice:** `RecursiveCharacterTextSplitter` is preferred over a simple character splitter because it preserves semantic boundaries. It tries the largest separators first, keeping paragraphs and sentences intact whenever possible.

**Interview Q: Why not larger chunks?**

> Smaller chunks (500 characters) improve retrieval precision by reducing the amount of irrelevant text returned with each match. Larger chunks contain more context but also more noise, diluting the semantic signal that the embedding model uses for similarity matching. The 50-character overlap protects context continuity at boundaries without significantly increasing the total chunk count.

---

### `utils/prompts.py` — System Prompt and Message Construction

**Why it exists:** Centralizes prompt engineering in one module so the hallucination prevention logic, fallback behavior, and message format are consistent and easy to audit.

**How it works:** The module defines a `SYSTEM_PROMPT` that instructs the LLM to answer only from supplied context and use a mandatory `FALLBACK_RESPONSE` when the answer is not present. The `build_messages()` function formats retrieved documents into numbered context blocks and constructs the OpenAI-compatible message list (system + user messages).

**Key design choice:** The fallback response is defined as a constant (`FALLBACK_RESPONSE`) rather than being inline in the prompt. This ensures consistency between the system prompt instruction and any code that checks for the fallback, and makes the fallback text easy to update in one place.

**Interview Q: How does the app prevent hallucination?**

> Three layers work together: **(1) Retrieval** limits the LLM's input to only document-sourced chunks, preventing it from drawing on training data. **(2) Relevance scoring** filters out weak matches that would provide insufficient grounding. **(3) The system prompt** explicitly forbids outside knowledge and requires the fallback response when the context does not contain the answer. This defense-in-depth approach means hallucination must bypass all three layers simultaneously.
