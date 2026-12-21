# Unreleased

## Dashboard demo

- Replaced the README demo clip with a shorter recording of the current dashboard answering a question in the default JSON answer format with hybrid retrieval, citing two records and opening the first source. The wait between the question and the answer is compressed 3x; the clip was recorded on CPU-only hardware.

## Structured answers (now the default)

- `--answer-format json` (or `ANSWER_FORMAT=json`) asks the model for JSON that matches a schema built for each question: every point must cite at least one review, and only the numbers of the supplied reviews are allowed. The result goes through the same citation validation and single repair as text mode.
- A full 30-case comparison on the benchmark machine (Ollama 0.32.5, `llama3.2` + `mxbai-embed-large`) justified switching the default: JSON mode reached answer success 0.96 and citation validity 0.96 (text: 0.84/0.84), expected-action accuracy 0.967 vs 0.867, support proxy 0.88 vs 0.82, abstention recall 1.000 in both, with 24 first-attempt answers and only 6 repair attempts vs 11 and 19, at lower mean latency (2.65 s vs 3.27 s). Reports: `evaluation/results/json-run/` and `evaluation/results/text-run/`. Text remains available via `--answer-format text` / `ANSWER_FORMAT=text` / the dashboard selector, including for models without structured-output support.
- Evaluation reports now record the answer format and how many cases were answered on the first attempt.
- The dashboard exposes the same choice as an **Answer format** selectbox in Local models and shows the mode (and any repair attempt) under each answer.
- Committed the clean `25b65ff` benchmark run that the portfolio publishes (`evaluation/results/v0.2.0-25b65ff-ollama-0.32.5/`): answer success 0.880, citation validity 0.880, 9 of 30 cases answered on the first attempt, 21 repairs, mean latency 27.4 s. The earlier `v0.2.0-ollama-0.32.5` run predates the repair step and stays for comparison.

## Hybrid retrieval (semantic + BM25, now the default)

- `--retrieval-mode hybrid` (or `RETRIEVAL_MODE=hybrid`) fuses a 50-deep semantic candidate pool and a 50-deep BM25 keyword pool with weighted reciprocal rank fusion (semantic ranks weighted ×4, k=60). `semantic` and `bm25` modes remain available via CLI flag, environment variable, and the dashboard **Retrieval mode** selector. The BM25 implementation moved from the evaluation layer into `vector.py` so production search and the evaluation baseline share one code path; the index is built from the store's documents and cached on the store object keyed by document IDs, falling back to semantic ranking when a store cannot supply document text.
- Equal-weight fusion measured worse than semantic-only on the bundled benchmark (recall@5 0.870 vs 0.913), so the stronger retriever is weighted higher. Weighted hybrid reached recall@5 0.923 / hit rate 1.000 / MRR@5 0.980 vs semantic 0.913 / 1.000 / 0.960 and BM25 0.770 / 0.880 / 0.753. End-to-end with JSON answers it matched semantic retrieval on answer success (0.96), citation validity (0.96), expected-action accuracy (0.967) and abstention recall (1.000), with 24 first-attempt answers and 6 repair attempts, at lower mean latency on this machine. The lexical support proxy was lower under hybrid evidence ordering (0.80 vs 0.88 for semantic+JSON) — recorded as a tradeoff of that heuristic, in `evaluation/results/hybrid-run/` alongside `json-run/`.
- Evaluation reports now compare all three retrievers: schema v4 additively extends v3 with `hybrid_retrieval` results and `semantic_baseline` observations, and records the retrieval mode in the configuration.

## Packaging and search

- The application now lives in a single `local_review_intelligence` package under `src/`. Installing it no longer adds top-level modules named `agent`, `main`, `vector`, `evaluation` or `dashboard` to the environment, and CI fails if the wheel ever ships files outside the package. The `local-ai-agent` command, `uv run streamlit run dashboard.py` and `uv run python main.py` work as before.
- Removed the duplicate copy of the bundled dataset from the repository root; the packaged copy is the only one.
- Semantic search no longer fetches the entire collection for every question. It requests only the top results it needs and widens the window only when filters reject too many. Tests check that the results are identical to ranking every review first. (Hybrid mode additionally loads document text for its BM25 index; see the hybrid retrieval section above.)

# Local AI Agent v0.2.0

## What changed

- Expanded the bundled RAG evaluation from 4 to 30 cases: 25 answerable cases across nine domains and 5 abstention cases.
- Bound evaluation relevance judgments to immutable content-derived source IDs and validated the dataset hash and row count.
- Added a deterministic BM25 keyword baseline alongside semantic retrieval.
- Added versioned JSON and Markdown reports with exact model digests, runtime versions, dataset/case hashes, per-case outcomes, rankings, and latency.
- Split end-to-end behavior into explicit metrics: expected-action accuracy, answer success rate, abstention recall, citation validity, and a lexical reference-term support proxy.
- Added stricter manifest/schema validation, duplicate-observation rejection, CLI/report tests, typing, coverage reporting, dependency auditing, package-asset checks, and installed-wheel smoke testing.
- Added a scoped security policy for the embedded-Chroma deployment boundary.
- Added a silent live-dashboard demo showing the real question trigger, answer, validated citations, and expanded evidence.

## Verified local benchmark

Runtime:

- Ollama `0.32.5`
- `llama3.2:latest` digest `a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72`
- `mxbai-embed-large:latest` digest `468836162de7f81e041c43663fedbbba921dcea9b9fefea135685a39b2d83dd8`
- 123 bundled restaurant reviews
- 30 evaluation cases; retrieval limit 5

Retrieval results on the 25 answerable cases:

| Metric | Semantic retrieval | BM25 baseline |
| --- | ---: | ---: |
| Recall@5 | 0.913 | 0.770 |
| Hit rate@5 | 1.000 | 0.880 |
| MRR@5 | 0.960 | 0.753 |

Model-dependent RAG results:

| Metric | Result |
| --- | ---: |
| Citation validity | 0.560 |
| Reference-term support proxy | 0.520 |
| Answer success rate | 0.560 |
| Abstention recall | 1.000 |
| Expected-action accuracy | 0.633 |
| Mean latency | 4.359 s |
| Median latency | 2.006 s |

Outcomes: 14 answered, 13 model abstentions, and 3 citation-validation rejections.

Authoritative artifacts:

- `evaluation/results/v0.2.0-ollama-0.32.5/evaluation-report.json`
- `evaluation/results/v0.2.0-ollama-0.32.5/README.md`
- `evaluation/results/v0.2.0-ollama-0.32.5/run.log`
- `docs/assets/local-ai-agent-v0.2-demo.mp4`

Report SHA-256: `5700748c2abe1b5446a850c08291c41e8bbab6aff663cd5ac783513880d02718`

## Verification

- 61 tests passed.
- Ruff check and format check passed.
- Mypy passed for six core modules.
- Coverage reports all six core modules, including `evaluation.py`: 84% overall. No arbitrary pass threshold is imposed.
- Wheel and source distribution passed Twine checks.
- Wheel contains both bundled evaluation/data assets and the installed CLI smoke test passed.
- Runtime dependency audit reported no known vulnerabilities other than one explicitly ignored advisory: `CVE-2026-45829` / `PYSEC-2026-311`.

## Evidence boundaries

These results apply only to the checked-in dataset, case manifest, model digests, runtime, retrieval limit, and machine recorded in the report. Known-positive relevance judgments are not exhaustive, so the semantic-versus-BM25 comparison is not evidence of general retrieval superiority. Citation validity checks whether citations resolve to retrieved evidence; the reference-term metric is a lexical support proxy, not claim-level factual-faithfulness evaluation.

The Chroma advisory exception is accepted only for embedded, process-local Chroma. It must be removed if a fixed compatible release becomes available or the application exposes/uses a remote Chroma server.
