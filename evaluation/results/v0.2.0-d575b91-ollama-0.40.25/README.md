# Evaluation report

Generated: `2026-12-21T00:44:00.289822Z`

## Scope

- Cases: **30** (25 answerable, 5 abstention)
- Chat model: `llama3.2`
- Answer format: `json`
- Retrieval mode: `hybrid`
- Embedding model: `mxbai-embed-large`
- Ollama runtime: `0.40.25`
- Evidence limit: **5**
- Dataset SHA-256: `8ace5c1cb728c3c8a355d90a414849ebd645e021aae8a5b32303ef310917254e`
- Cases SHA-256: `b46d008043ad5a815fc6f9563362901f2a4368a408739c811ae80a614556a141`

## Retrieval comparison

| Retriever | Recall@k | Hit rate@k | MRR@k |
| --- | ---: | ---: | ---: |
| Semantic | 0.913 | 1.000 | 0.960 |
| BM25 keyword baseline | 0.770 | 0.880 | 0.753 |
| Hybrid (semantic + BM25) | 0.923 | 1.000 | 0.980 |

## Model-dependent results

| Metric | Score |
| --- | ---: |
| Citation validity | 0.960 |
| Reference-term support proxy | 0.820 |
| Expected-action accuracy | 0.967 |
| Answer success (answerable cases) | 0.960 |
| Abstention recall (abstention cases) | 1.000 |

## Answer diagnostics

- Outcomes: `{"answered": 24, "model_abstention_confirmed_after_repair": 6}`
- Initial validation reasons: `{"clean_abstention": 6}`
- Final non-success reasons: `{"clean_abstention": 6}`
- Repair attempts: **6**
- Successful repairs: **0**
- Answered on the first attempt: **24**

## Timing

- Total RAG latency: **1557.42s**
- Mean per case: **51913.9ms**
- Median per case: **54041.9ms**

These scores describe this fixed dataset, case set, retrieval limit, and local model configuration. Relevance judgments are known-positive, not exhaustive. The reference-term support score is a transparent heuristic, not an LLM judge or a general factuality guarantee.
