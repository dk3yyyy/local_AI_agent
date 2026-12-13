# Evaluation report

Generated: `2026-12-13T21:41:56.353621Z`

## Scope

- Cases: **30** (25 answerable, 5 abstention)
- Chat model: `llama3.2`
- Answer format: `text`
- Embedding model: `mxbai-embed-large`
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
| Citation validity | 0.840 |
| Reference-term support proxy | 0.820 |
| Expected-action accuracy | 0.867 |
| Answer success (answerable cases) | 0.840 |
| Abstention recall (abstention cases) | 1.000 |

## Answer diagnostics

- Outcomes: `{"answered": 11, "answered_after_repair": 10, "citation_validation_rejection_after_repair": 1, "model_abstention_confirmed_after_repair": 7, "model_abstention_preserved_after_failed_repair": 1}`
- Initial validation reasons: `{"clean_abstention": 13, "missing_citations": 6}`
- Final non-success reasons: `{"clean_abstention": 7, "embedded_control_token": 2}`
- Repair attempts: **19**
- Successful repairs: **10**
- Answered on the first attempt: **11**

## Timing

- Total RAG latency: **98.15s**
- Mean per case: **3271.7ms**
- Median per case: **2942.1ms**

These scores describe this fixed dataset, case set, retrieval limit, and local model configuration. Relevance judgments are known-positive, not exhaustive. The reference-term support score is a transparent heuristic, not an LLM judge or a general factuality guarantee.
