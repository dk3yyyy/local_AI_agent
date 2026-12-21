# 🍕 Local Restaurant Review Intelligence

[![CI](https://github.com/dk3yyyy/local_AI_agent/actions/workflows/ci.yml/badge.svg)](https://github.com/dk3yyyy/local_AI_agent/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A local-first review-intelligence application powered by Ollama and embedded ChromaDB. Explore the bundled restaurant dataset or map almost any review CSV, then filter the evidence and ask grounded questions with validated source citations.

By default, runtime review data, embeddings, and prompts are processed by embedded Chroma and Ollama on the same machine. If `OLLAMA_HOST` points to another computer or hosted endpoint, prompts and retrieved review excerpts are sent there. Installing dependencies and downloading models also use the network.

<p align="center">
  <img src="docs/assets/review-intelligence-dashboard.jpg" alt="Review-intelligence dashboard showing 123 reviews, rating metrics, a five-star distribution chart, a review table, and the grounded-question input" width="100%">
</p>

<p align="center"><em>The bundled dataset in its populated dashboard state: adaptive metrics, rating distribution, review evidence, and the question surface in one view.</em></p>

## Highlights

- **Visual dashboard:** adaptive metrics, distribution charts, rating/date/category filters, a review browser, and a grounded-question surface.
- **Validated citations:** short evidence citations map strictly to stable retrieved source IDs; an invalid or premature-abstention response gets one bounded correction attempt, then invented or missing citations fail safely.
- **Safe offline state:** analytics still load when Ollama is unavailable, while the app shows exact setup commands instead of crashing.
- **Adaptive CSV upload:** automatically detect common headers, manually map unfamiliar names, and isolate every dataset in content-addressed Chroma storage.
- **Reconciled indexing:** content-derived IDs survive reordering; additions, changed records, and deletions are synchronized safely.
- **Measured RAG:** a versioned 30-case evaluation across nine answerable domains plus abstention compares semantic, BM25 keyword, and hybrid retrieval, then measures citation validity, a transparent reference-term support proxy, expected-action accuracy, answer success, and abstention recall.
- **Installable CLI:** the packaged `local-ai-agent` command exposes status, ask, chat, and evaluate workflows.
- **Local execution by default:** Ollama handles embeddings and answer generation unless a remote host is explicitly configured.

See the [architecture diagram and boundary notes](docs/architecture.md).

## Live workflow demo

[Watch the silent 29-second dashboard demo](docs/assets/local-ai-agent-v0.2-demo.mp4). It shows the bundled 123-review dataset, a question about the crust, a JSON-mode answer with hybrid retrieval citing two records, and the first source record opened. The wait between the question and the answer is compressed 3x in the edit; the clip was recorded on CPU-only hardware with `llama3.2` and `mxbai-embed-large`.

## Requirements

- [Python 3.11 or newer](https://www.python.org/downloads/)
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [Ollama](https://ollama.com/download) for semantic indexing, questions, and evaluations; the analytics dashboard still works without it
- Enough local memory and disk space for the selected models

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/dk3yyyy/local_AI_agent.git
cd local_AI_agent
uv sync
```

### 2. Start Ollama for semantic questions

The Ollama desktop application starts the service automatically on supported systems. For a manual or headless installation, run:

```bash
ollama serve
```

Keep that process running in another terminal.

You can skip this step for an analytics-only dashboard preview. Metrics, filters, charts, and review browsing remain available while the question input shows the model setup required.

### 3. Download the required models

```bash
ollama pull mxbai-embed-large
ollama pull llama3.2
```

| Model | Purpose |
| --- | --- |
| `mxbai-embed-large` | Creates embeddings for semantic review retrieval |
| `llama3.2` | Generates answers from retrieved review evidence |

Model downloads can be several gigabytes. The application never downloads them silently.

### 4. Launch the dashboard

```bash
uv run streamlit run dashboard.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

The dashboard can immediately display dataset metrics and reviews. AI questions are enabled only after Ollama and both required models pass the health check.

## Dashboard workflow

1. Use the bundled 123-review dataset or upload a CSV.
2. Confirm the suggested column mapping. Only review text is required.
3. Filter by any mapped ratings, dates, sentiments, restaurants, or countries.
4. Review the adaptive metrics, distribution chart, and matching rows.
5. Optionally choose the answer format and retrieval mode in **Local models**: `JSON`
   (default) asks for structured points that each cite only supplied reviews; `Text`
   writes freeform prose with `[n]` citations. Retrieval defaults to `Hybrid`
   (semantic + BM25); `Semantic` and `BM25 keyword` are also available. Both pass
   through the same citation validation, and the modes used are shown under each answer.
6. Ask a question and expand the source records beneath the answer.

Common headers are detected automatically, including:

| Role | Examples |
| --- | --- |
| Review text | `Review`, `Review Text`, `Feedback`, `Comment`, `Body` |
| Title | `Title`, `Review Title`, `Headline`, `Subject` |
| Date | `Date`, `Review Date`, `Published On`, `Created At` |
| Rating | `Rating`, `Stars`, `Score`, `Review Score` |
| Sentiment | `Sentiment`, `Polarity`, `Label` |
| Restaurant | `Restaurant Name`, `Restaurant`, `Venue`, `Business` |
| Country | `Country`, `Nation`, `Market`, `Region` |

For unfamiliar names, select the role manually in the mapping panel. Unmapped columns are preserved as source metadata and included in indexed context. A dataset such as this works without a rating column:

```text
Country,Restaurant Name,Sentiment,Review Title,Review Date,Review
```

Review text cannot be empty. Mapped ratings must be integers from 1 through 5, and supplied mapped dates must be valid. Uploads are limited to 10 MB.

## Terminal commands

Check the dataset, Ollama service, and required models without starting indexing:

```bash
uv run local-ai-agent status
```

Ask one question:

```bash
uv run local-ai-agent ask "What do guests say about the crust?"
```

Start an interactive terminal session:

```bash
uv run local-ai-agent chat
```

Run the measured RAG evaluation against the configured local models:

```bash
uv run local-ai-agent evaluate
```

Write a reproducible machine-readable report and a Markdown summary:

```bash
uv run local-ai-agent evaluate --report-dir evaluation/results/my-run
```

Structured (JSON) answers are the default. The model must return JSON that matches a schema
built for each question: every point carries at least one citation, and only the numbers of the
reviews actually supplied are allowed. The reply is converted to cited prose and checked by the
same citation validation as text mode, with the same single repair attempt. Pass
`--answer-format text` (or `ANSWER_FORMAT=text`) for the original freeform prose mode, which is
also the fallback for chat models without structured-output support.

```bash
uv run local-ai-agent ask "What do guests say about the crust?"            # JSON (default)
uv run local-ai-agent ask "What do guests say about the crust?" --answer-format text
```

On the 30-case benchmark (this machine, Ollama 0.32.5, `llama3.2` + `mxbai-embed-large`
digests matching the committed reports), JSON mode beat text mode on every model-dependent
metric: answer success 0.96 vs 0.84, citation validity 0.96 vs 0.84, expected-action accuracy
0.967 vs 0.867, support proxy 0.88 vs 0.82, with abstention recall 1.000 in both. JSON answered
24 cases on the first attempt with only 6 repair attempts (all abstention confirmations) and
lower mean latency (2.65s vs 3.27s), vs 11 first-attempt answers and 19 repairs in text mode.
The full reports are in `evaluation/results/json-run/` and `evaluation/results/text-run/`;
reproduce the comparison with:

```bash
uv run local-ai-agent evaluate --answer-format text --report-dir evaluation/results/text-run
uv run local-ai-agent evaluate --report-dir evaluation/results/json-run
```

Hybrid retrieval (semantic + BM25) is the default retrieval mode. It fuses a 50-deep
semantic candidate pool and a 50-deep BM25 keyword pool with weighted reciprocal rank
fusion (semantic ranks weighted ×4). Equal-weight fusion measured worse than
semantic-only on this benchmark, so the stronger embedding ranking carries more weight
while exact keyword hits can still surface. On the same 30 cases, hybrid retrieval
reached recall@5 0.923 / hit rate 1.000 / MRR@5 0.980, vs semantic 0.913 / 1.000 / 0.960
and BM25 0.770 / 0.880 / 0.753. End-to-end with JSON answers, hybrid kept answer success
0.96, citation validity 0.96, expected-action accuracy 0.967 and abstention recall 1.000,
with 24 first-attempt answers and 6 repair attempts — identical headline outcomes to
semantic retrieval. The lexical support proxy was lower under hybrid evidence ordering
(0.80 vs 0.88); treat that as a known tradeoff of the heuristic, not a factuality proof.
The committed report is in `evaluation/results/hybrid-run/`; reproduce the retrieval
comparison with:

```bash
uv run local-ai-agent evaluate --report-dir evaluation/results/hybrid-run
uv run local-ai-agent evaluate --retrieval-mode semantic --report-dir evaluation/results/semantic-run
```

For stores that cannot supply document text for a BM25 index, hybrid search falls back
to semantic ranking. Each report records its answer format, retrieval mode, and how many
cases were answered on the first attempt, alongside repairs, citation validity, answer
success and latency.

The versioned case manifest is tied to the dataset SHA-256 and uses immutable
content-derived source IDs for gold relevance. The report records model tags
and immutable Ollama digests, dataset and case-set hashes, retrieval limit,
runtime versions, per-case RAG, semantic-baseline, and BM25 rankings, and aggregate
metrics. Report schema v3 additively extended v2 with answer diagnostics, and v4
additively extends v3 with `hybrid_retrieval` results; consumers should branch
on `schema_version` before reading those fields. Each RAG observation records the
initial and final structured validation reasons and whether a repair was
attempted. Raw initial and repair model responses are omitted by default; pass
`--include-raw-responses` only when those diagnostics are needed. The CLI and
dashboard continue to expose only validated answers or safe fallback messages.
Raw model responses may echo source review text, so treat opted-in evaluation
artifacts as potentially sensitive and review or redact them before sharing or
committing.
Retrieval quality is reported as recall@k, hit rate@k, and MRR@k for
semantic search, the BM25 baseline, and hybrid retrieval when present. Relevance judgments are known-positive,
not exhaustive. The generated report is evidence for this fixed benchmark
configuration, not a claim about general RAG performance.

The original source-tree command remains available for development:

```bash
uv run python main.py
```

Use `--help` on the main command or a subcommand to see model, host, dataset, rating, date, sentiment, restaurant, country, retrieval-mode, answer-format, and evidence-limit options. The CLI auto-detects recognized aliases; use the dashboard mapping panel for unfamiliar column names.

## Configuration

The defaults can be changed through command options, dashboard controls, or these environment variables:

| Variable | Default |
| --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` |
| `CHAT_MODEL` | `llama3.2` |
| `EMBEDDING_MODEL` | `mxbai-embed-large` |
| `ANSWER_FORMAT` | `json` (or `text`) |
| `RETRIEVAL_MODE` | `hybrid` (or `semantic` / `bm25`) |
| `LOCAL_AI_STORAGE_ROOT` | `~/.local/share/local-ai-agent` |

## Storage and indexing

Every normalized review receives a content-derived source ID. The dataset fingerprint is calculated from the sorted record digests, so row reordering does not create a new dataset. The fingerprint automatically derives both the Chroma database directory and collection name under `LOCAL_AI_STORAGE_ROOT`.

Validated uploads are retained under `<storage-root>/uploads/`. Their embedded Chroma databases live under `<storage-root>/chroma/<dataset-fingerprint>/`. Identical content and mapping reuse storage; changed datasets are isolated automatically.

On startup, reconciliation compares desired content IDs with Chroma. New IDs are embedded, changed records receive new IDs, and stale IDs from deleted or changed records are removed. Interrupted embedding runs retry the records that are still missing.

To remove local application data and indexes, stop the application and delete the configured `LOCAL_AI_STORAGE_ROOT`. This deletes local indexes and retained uploads; it does not remove Ollama models.

## Tests and quality checks

Run the complete test suite:

```bash
uv run python -m unittest discover -s tests -v
```

The suite covers:

- schema alias detection and manual column mapping;
- optional rating, date, sentiment, restaurant, and country fields;
- content-derived IDs and order-independent dataset fingerprints;
- Chroma recovery plus addition, change, and deletion reconciliation;
- automatic database and collection isolation;
- adaptive rating, date, and categorical filtering;
- Ollama health states;
- evidence-alias-to-source citation validation and model abstention;
- the 30-case evaluation set, BM25 baseline, hybrid fusion (candidate pools,
  weighted RRF, index caching, and semantic fallback), retrieval metrics, and decomposed
  answer, citation, support-proxy, and abstention metrics;
- evaluation-report serialization and credential-safe provenance;
- deterministic upload storage;
- Streamlit rendering without Ollama.

Run the same quality gates used by CI:

```bash
uv run --with coverage==7.13.4 coverage run -m unittest discover -s tests -v
uv run --with coverage==7.13.4 coverage report
uv run --with mypy==1.18.2 mypy
uvx --from ruff==0.16.1 ruff check .
uvx --from ruff==0.16.1 ruff format --check .
uv export --frozen --no-dev --format requirements-txt \
  --no-emit-project -o /tmp/runtime-requirements.txt
uvx --from pip-audit==2.10.1 pip-audit \
  -r /tmp/runtime-requirements.txt --progress-spinner off \
  --ignore-vuln CVE-2026-45829 \
  --ignore-vuln PYSEC-2026-3813 \
  --ignore-vuln PYSEC-2026-3814 \
  --ignore-vuln PYSEC-2026-3815 \
  --ignore-vuln PYSEC-2026-4403 \
  --ignore-vuln PYSEC-2026-4404 \
  --ignore-vuln PYSEC-2026-4405 \
  --ignore-vuln PYSEC-2026-4406
```

GitHub Actions tests Python 3.11 and Python 3.14 and reports coverage for all
six core Python modules, including `evaluation.py`. On Python 3.11 it also runs
static typing, Ruff, formatting, the runtime-dependency audit, package build,
and an installed-CLI smoke test. Coverage remains visible without an arbitrary
pass threshold.

## Project layout

```text
.
├── src/local_review_intelligence/   # The installable package (nothing else is installed)
│   ├── agent.py                     # Answer generation and source-ID validation
│   ├── cli.py                       # Status, ask, chat, and evaluate CLI (`local-ai-agent`)
│   ├── dashboard.py                 # Streamlit review-intelligence dashboard
│   ├── dashboard_support.py         # Validated, content-addressed CSV uploads
│   ├── evaluation.py                # RAG evaluation runner and metrics
│   ├── ollama_health.py             # Ollama and model preflight checks
│   ├── vector.py                    # Validation, identity, reconciliation, and retrieval
│   └── data/                        # Bundled reviews and the curated RAG evaluation set
├── dashboard.py                     # Thin launcher for `streamlit run dashboard.py`
├── main.py                          # Thin launcher for `python main.py`
├── docs/architecture.md             # Architecture and privacy boundaries
├── docs/architecture.svg            # Editable architecture diagram
├── evaluation/results/              # Versioned JSON and Markdown benchmark reports
├── SECURITY.md                      # Reporting policy and scoped risk acceptance
├── tests/                           # Unit, integration, evaluation, and dashboard tests
├── pyproject.toml
└── uv.lock
```

## Dependency audit

ChromaDB is declared directly at the newest PyPI release verified during this update (`1.5.9`). The locked dependencies were refreshed to clear every pip-audit finding that has a fixed release (including Streamlit 1.68 / Pillow 13 and urllib3 2.8). The remaining findings have no fixed release and are ignored in CI under the scoped exceptions documented in [SECURITY.md](SECURITY.md): four Chroma HTTP-server advisories (`PYSEC-2026-311` / `CVE-2026-45829`, `PYSEC-2026-3813`, `PYSEC-2026-3814`, `PYSEC-2026-3815`), which require the Chroma HTTP server this application never starts (it uses embedded Chroma), and four `orjson` advisories (`PYSEC-2026-4403` through `PYSEC-2026-4406`) triggered only by inputs this application does not construct. CI fails on every other known vulnerability.

## Current limitations

- Semantic questions and measured evaluations require a reachable Ollama service and both configured models.
- The default JSON answer format requires the chat model/Ollama endpoint to honour structured-output schemas; use text mode (`--answer-format text`, `ANSWER_FORMAT=text`, or the dashboard selector) for models without that support.
- Browser uploads remain limited to 10 MB. Large datasets require a future chunked/local-path ingestion path rather than merely increasing Streamlit's limit.
- Rating, date, sentiment, restaurant, and country filters are applied to ranked results. Semantic search asks Chroma for only the top results it needs and widens the window (four times larger each step) only when filters reject too many. Hybrid/BM25 search additionally loads document text to build its keyword index (cached for the lifetime of the store object, keyed by document IDs). Very selective filters on very large collections can still rank many reviews; filtering inside the index is the next step.
- Automatic mapping is conservative. Unfamiliar or ambiguous headers require confirmation in the dashboard.
- Sentiment labels are displayed and filtered as supplied. The application does not infer sentiment when the dataset lacks a sentiment column.
- The reference-term support proxy checks expected terms against answers and cited source text; it is not an LLM judge or proof that every claim is correct.
- Topic modeling and reranking are not implemented. Hybrid retrieval fuses semantic and BM25 candidate pools; it does not rerank them with a cross-encoder or LLM judge.
- BM25 keyword search runs over document text loaded from the vector store (cached per store contents). Very large collections would benefit from a persisted index and filtering inside the index instead of post-filtering ranked candidates.
- The application does not provide authentication or multi-user isolation and should not be exposed directly as a shared public service.

## License

Licensed under the [MIT License](LICENSE).
