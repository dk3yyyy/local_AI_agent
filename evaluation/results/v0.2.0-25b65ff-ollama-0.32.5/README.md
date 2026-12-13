# Evaluation report

Generated: `2026-08-01T10:38:12.411338Z`

## Scope

- Cases: **30** (25 answerable, 5 abstention)
- Chat model: `llama3.2:latest`
- Answer format: `text`
- Embedding model: `mxbai-embed-large:latest`
- Ollama runtime: `0.32.5`
- Evidence limit: **5**
- Dataset SHA-256: `8ace5c1cb728c3c8a355d90a414849ebd645e021aae8a5b32303ef310917254e`
- Cases SHA-256: `b46d008043ad5a815fc6f9563362901f2a4368a408739c811ae80a614556a141`

## Retrieval comparison

| Retriever | Recall@k | Hit rate@k | MRR@k |
| --- | ---: | ---: | ---: |
| Semantic | 0.913 | 1.000 | 0.960 |
| BM25 keyword baseline | 0.770 | 0.880 | 0.753 |

## Model-dependent results

| Metric | Score |
| --- | ---: |
| Citation validity | 0.880 |
| Reference-term support proxy | 0.860 |
| Expected-action accuracy | 0.900 |
| Answer success (answerable cases) | 0.880 |
| Abstention recall (abstention cases) | 1.000 |

## Answer diagnostics

- Outcomes: `{"answered": 9, "answered_after_repair": 13, "citation_validation_rejection_after_repair": 1, "model_abstention_confirmed_after_repair": 6, "model_abstention_preserved_after_failed_repair": 1}`
- Initial validation reasons: `{"clean_abstention": 12, "missing_citations": 8, "unknown_citation": 1}`
- Final non-success reasons: `{"clean_abstention": 6, "embedded_control_token": 2}`
- Repair attempts: **21**
- Successful repairs: **13**
- Answered on the first attempt: **9**

## Timing

- Total RAG latency: **822.75s**
- Mean per case: **27425.1ms**
- Median per case: **26117.3ms**

These scores describe this fixed dataset, case set, retrieval limit, and local model configuration. Relevance judgments are known-positive, not exhaustive. The reference-term support score is a transparent heuristic, not an LLM judge or a general factuality guarantee.
