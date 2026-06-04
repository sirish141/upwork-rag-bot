# Technical Summary

This document covers the key challenges faced during development, how AI tools assisted the process, and why I believe I am a strong candidate for this role.

---

## Difficulties Faced

### 1. Chunking Technical Documentation

API documentation is structurally complex — concepts spread across headings, tables, code examples, and parameter lists. A single OAuth flow explanation might span 2–3 pages, mixing protocol steps with endpoint URLs, header requirements, and error response formats. Naively splitting this content at fixed character boundaries fragments meaning and degrades retrieval quality.

I used `chunk_size=500` with `chunk_overlap=50` to balance granularity with context preservation. The `RecursiveCharacterTextSplitter` is particularly well-suited for this content because it tries paragraph boundaries (`\n\n`) first, then sentence boundaries (`\n`, `. `), before falling back to character-level splits. This hierarchy keeps semantic units — a complete parameter description, a full error code entry, or an entire authentication step — intact whenever their length permits.

The 50-character overlap was chosen deliberately: it is large enough to capture the tail of a sentence that introduces context for the next chunk, but small enough to avoid significant duplication in the vector store. In testing, this overlap prevented the kind of "split-sentence" fragmentation where a question about token validity would match a chunk containing "the OAuth access token is valid" but miss the actual answer ("for 24 hours") because it landed in the next chunk.

### 2. Retrieval Accuracy

Early retrieval tests showed that generic queries sometimes pulled tangentially related chunks. For example, a question about rate limits might retrieve chunks that mention "limits" in the context of pagination or file upload size, rather than the actual rate-limiting policy. This noise dilutes the LLM's context window and increases the risk of irrelevant or confused answers.

I addressed this through multiple reinforcing strategies:

- **Normalized embeddings** — The `HuggingFaceEmbeddings` instance is configured with `normalize_embeddings=True`, ensuring that cosine similarity comparisons are stable regardless of text length or vocabulary density. Without normalization, longer chunks can have inflated magnitudes that skew similarity scores.
- **Relevance score thresholds** — By using relevance-scored retrieval, the system can detect when even the best-matching chunks are poor fits for the query. This prevents the LLM from receiving context that appears relevant by keyword overlap but lacks the actual answer.
- **Controlled retrieval depth (k=3)** — Three chunks provide enough context for comprehensive answers while avoiding the "more is worse" problem where additional low-relevance chunks dilute the signal. Each additional chunk beyond the top few tends to add noise rather than information for focused API documentation questions.

### 3. Prompt Design for Grounded Answers

Designing a prompt that prevents hallucination while still allowing useful, natural-sounding answers required several iterations. Early versions were either too restrictive (producing terse, unhelpful responses) or too permissive (allowing the model to "fill in the gaps" with plausible but undocumented information).

The final system prompt explicitly forbids guessing, fabricating, or inferring undocumented information:

```
You are a Senior Upwork API Consultant.

Answer ONLY using the supplied context.
Do not use outside knowledge.
If the answer is not present in the provided context, respond exactly:
I'm sorry, but the provided documentation does not contain that information.

When the context supports an answer, be concise and specific.
```

Key design decisions in the prompt:

- **Role assignment ("Senior Upwork API Consultant")** gives the model a professional persona that naturally produces structured, technical responses.
- **Explicit prohibition ("Do not use outside knowledge")** is more effective than implicit constraints because it directly addresses the most common failure mode.
- **Mandatory fallback response** ensures the model admits ignorance in a consistent, testable format rather than generating speculative answers that sound authoritative.
- **Conciseness instruction** prevents the model from padding short answers with restated context or generic caveats.

### 4. Hallucination Prevention

Beyond prompt engineering, I implemented a retrieval-level guard that acts as the first line of defense. The system checks relevance scores from ChromaDB's similarity search — if all retrieved chunks fall below a confidence threshold, the system can return the fallback response without calling the LLM at all. This provides two benefits:

1. **Cost savings** — Skipping the LLM call when no relevant context exists avoids unnecessary API charges.
2. **Source-level prevention** — Hallucination is prevented at the retrieval layer before the LLM ever sees the query, eliminating the possibility that a creative model will generate a plausible-sounding answer from insufficient evidence.

The three-layer defense operates as follows:

| Layer | Mechanism | What It Prevents |
|---|---|---|
| **Retrieval** | Only document-sourced chunks reach the LLM | Prevents the model from drawing on training data |
| **Relevance scoring** | Filters out low-confidence matches | Prevents weak context from reaching the prompt |
| **System prompt** | Explicit instruction to refuse unsupported questions | Catches cases where context is present but insufficient |

This defense-in-depth approach means hallucination must bypass all three layers simultaneously — a significantly higher bar than any single mechanism alone.

### 5. API Latency and User Experience

DeepInfra API calls introduce variable latency depending on model load, prompt length, and network conditions. I needed to provide meaningful latency feedback without conflating different sources of delay.

I isolated latency measurement to the `call_llm()` function call (not retrieval, not prompt construction, not Streamlit rendering) so users see the true LLM generation time:

```python
with st.spinner("Generating grounded answer..."):
    api_start_time = time.time()
    answer = call_llm(messages, settings)
    api_end_time = time.time()

latency_seconds = api_end_time - api_start_time
```

The Streamlit UI uses spinners during both the retrieval phase ("Retrieving relevant documentation...") and the generation phase ("Generating grounded answer...") to keep the interface responsive. Users can distinguish between retrieval time (local embedding + ChromaDB query) and generation time (remote API call), which is valuable for debugging performance issues.

---

## How AI Tools Assisted

### Architecture Planning

AI tools helped evaluate trade-offs between different RAG architectures. I considered several approaches:

- **Map-reduce prompting** — Process each chunk independently, then synthesize. Rejected because it multiplies API calls and adds latency for a relatively small document set.
- **Stuff-style prompting** — Concatenate all retrieved chunks into a single prompt. Selected for simplicity, transparency, and compatibility with the assignment's requirements.
- **Different chunk sizes** — Tested 256, 500, and 1000-character chunks. 500 characters provided the best precision-context trade-off for API documentation.
- **Embedding model selection** — Compared `all-MiniLM-L6-v2` (fast, 384-dim) vs. larger models. MiniLM's speed and quality were sufficient for this document size.

The final architecture uses a straightforward retrieval-then-generate pattern that prioritizes **explainability** — every step is visible, auditable, and easy to debug.

### Debugging

During development, AI assisted in diagnosing several non-obvious issues:

- **ChromaDB persistence issues** — Early versions did not properly delete the existing collection before re-ingestion, causing duplicate chunks to accumulate and degrade retrieval quality.
- **PDF extraction edge cases** — Some pages returned `None` from `pypdf`'s `extract_text()`, causing concatenation errors. AI helped identify the need for explicit `None` handling and page-level extraction validation.
- **Encoding problems** — Certain PDF character encodings produced garbled text that embedded poorly. The sanity check with sample preview was implemented specifically to catch these issues early.

This assistance accelerated the debugging cycle by identifying root causes faster than trial-and-error alone.

### Documentation

AI helped structure the README, interview preparation notes, and this technical summary to ensure thorough coverage of all assignment requirements. The interview Q&A section in particular benefited from AI's ability to anticipate common technical questions and formulate precise, defensible answers.

### Refactoring

After the initial implementation worked end-to-end, AI suggested several architectural improvements:

- **Separating the embedding function** into its own function (`create_embeddings()`) for reuse between ingestion and retrieval, ensuring both use identical embedding configuration.
- **Adding relevance scoring** to the retrieval pipeline as an additional hallucination prevention layer.
- **Using a frozen dataclass** for `Settings` to prevent accidental mutation of configuration values during runtime.
- **Extracting chunking logic** into `utils/chunking.py` with input validation and chunk validation, making the chunking pipeline independently testable.

### Full Understanding Maintained

Throughout this process, I maintained full understanding of every line of code and every design decision. AI tools served as a **productivity multiplier**, not a replacement for engineering judgment. Every suggestion was evaluated against the project's requirements, tested in context, and accepted or rejected based on its merits. The final codebase reflects deliberate engineering choices, not blindly applied recommendations.

---

## Why I Am a Strong Candidate

### 1. I build AI systems with production guardrails, not just demos.

This project includes:

- **Environment-based secret management** — API keys are loaded from `.env`, never hardcoded, and excluded from version control via `.gitignore`.
- **Explicit hallucination prevention** at both the retrieval and prompt layers — defense-in-depth rather than relying on a single mechanism.
- **Source evidence display** — Every answer shows the exact documentation snippets used, enabling users to verify accuracy independently.
- **Meaningful error handling** throughout — from PDF validation (`FileNotFoundError`, `ValueError` for image-only PDFs) to API response parsing (`RuntimeError` for malformed responses) to user-facing Streamlit error messages.
- **Input validation** at every boundary — empty queries, blank chunks, missing credentials, and invalid configuration are all caught with clear error messages.

I understand that AI applications need **trust boundaries**. A chatbot that occasionally hallucinates is worse than one that admits "I don't know" — it erodes user confidence and can lead to incorrect API integrations.

### 2. I can explain every technical decision and its trade-offs.

| Decision | Rationale | Trade-off |
|---|---|---|
| `chunk_size=500` | Balances retrieval precision vs. context completeness | Smaller chunks improve matching but may split complex explanations |
| `chunk_overlap=50` | Preserves cross-boundary context | Increases total chunk count by ~10% |
| `temperature=0.2` | Deterministic, consistent responses for technical content | Slightly less natural language variation |
| `k=3` retrieval depth | Enough evidence without prompt noise | May miss relevant info in 4th+ chunk |
| Normalized embeddings | Stable cosine similarity regardless of text length | Marginal compute overhead during embedding |
| Frozen dataclass | Prevents accidental config mutation | Requires creating new instances for changes |
| `requests` over OpenAI SDK | Matches assignment stack, minimal dependencies | Manual response parsing required |

For every parameter, module boundary, and architectural choice, I can walk through the reasoning, discuss alternatives, and explain when a different choice would be appropriate.

### 3. I write maintainable, reviewable code.

The project demonstrates software engineering practices that matter in production:

- **Modular architecture** — Each module has a single responsibility (`config.py` owns settings, `rag.py` owns retrieval, `llm.py` owns the API call). Changing the LLM provider requires modifying only `llm.py`.
- **Typed dataclasses** — `Settings` is a frozen, typed dataclass with explicit fields, not a dictionary of loosely typed values.
- **Comprehensive docstrings** — Every function has a docstring documenting its purpose, arguments, return values, and raised exceptions. The codebase is self-documenting.
- **Clear naming conventions** — Functions like `load_pdf()`, `extract_text()`, `create_chunks()`, `retrieve_documents()`, and `call_llm()` describe exactly what they do.
- **Explicit error handling** — Every failure mode produces a specific, actionable error message. No silent failures, no generic "something went wrong" messages.
- **Separation of concerns** — Prompt engineering lives in `utils/prompts.py`, chunking in `utils/chunking.py`, and configuration in `config.py`. Cross-module dependencies are minimal and explicit.

This codebase is easy to test, extend, and hand off to other engineers. A new team member could read the module docstrings and understand the architecture in minutes.
