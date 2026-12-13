import os
import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd
from langchain_core.documents import Document

from local_review_intelligence.vector import (
    DEFAULT_DATA_PATH,
    ReviewDataError,
    _documents_and_ids,
    create_vector_store,
    dataset_fingerprint,
    dataset_storage,
    dataset_summary,
    index_count,
    load_reviews,
    search_reviews,
)


class DeterministicEmbeddings:
    def __init__(self) -> None:
        self.document_batches: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_batches.append(list(texts))
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    @staticmethod
    def _vector(text: str) -> list[float]:
        total = sum(text.encode("utf-8"))
        return [float((total + offset) % 17) for offset in range(8)]


class FailingEmbeddings(DeterministicEmbeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("simulated embedding failure")


class FakeVectorStore:
    def __init__(self, results: list[tuple[Document, float]]) -> None:
        self.results = results
        self.requested_k: int | None = None
        self.requested: list[int] = []
        self.get_calls = 0

    def get(self, *, include: list[str]) -> dict[str, list[str]]:
        self.get_calls += 1
        return {"ids": [str(index) for index in range(len(self.results))]}

    def similarity_search_with_score(
        self, query: str, *, k: int
    ) -> list[tuple[Document, float]]:
        self.requested_k = k
        self.requested.append(k)
        return self.results[:k]


def _ranked_reviews(count: int) -> list[tuple[Document, float]]:
    return [
        (
            Document(
                page_content=f"Review {index}",
                metadata={
                    "rating": index % 5 + 1,
                    "date": f"2024-{index % 12 + 1:02d}-{index % 28 + 1:02d}",
                    "sentiment": "positive" if index % 3 else "negative",
                },
                id=f"r{index}",
            ),
            index / count,
        )
        for index in range(count)
    ]


def _full_scan(
    results: list[tuple[Document, float]], limit: int, **filters: object
) -> list[str]:
    """The previous behaviour: rank every review, filter, keep the first `limit`."""
    store = FakeVectorStore(results)
    matches = search_reviews(  # type: ignore[arg-type]
        store, "pizza", limit=len(results), retrieval_mode="semantic", **filters
    )
    return [match.document.id or "" for match in matches][:limit]


class ReviewDataTest(unittest.TestCase):
    def test_default_dataset_path_is_independent_of_working_directory(self) -> None:
        previous_directory = Path.cwd()
        with tempfile.TemporaryDirectory() as temporary_directory:
            try:
                os.chdir(temporary_directory)
                dataframe = load_reviews()
            finally:
                os.chdir(previous_directory)

        self.assertEqual(len(dataframe), 123)
        self.assertTrue(DEFAULT_DATA_PATH.is_file())
        self.assertEqual(DEFAULT_DATA_PATH.name, "realistic_restaurant_reviews.csv")
        self.assertEqual(DEFAULT_DATA_PATH.parent.name, "data")

    def test_rejects_missing_columns(self) -> None:
        dataframe = pd.DataFrame({"Title": ["Only a title"]})

        with self.assertRaisesRegex(ReviewDataError, "review text column"):
            load_reviews(dataframe)

    def test_rejects_invalid_rating_and_date(self) -> None:
        dataframe = pd.DataFrame(
            {
                "Title": ["Bad row"],
                "Date": ["not-a-date"],
                "Rating": [7],
                "Review": ["Invalid values"],
            }
        )

        with self.assertRaisesRegex(ReviewDataError, "Rating"):
            load_reviews(dataframe)

    def test_dataset_summary_is_deterministic(self) -> None:
        dataframe = load_reviews(
            pd.DataFrame(
                {
                    "Title": ["A", "B", "C"],
                    "Date": ["2024-01-01", "2024-02-01", "2024-03-01"],
                    "Rating": [1, 4, 5],
                    "Review": ["Bad", "Good", "Great"],
                }
            )
        )

        summary = dataset_summary(dataframe)

        self.assertEqual(summary.total_reviews, 3)
        self.assertAlmostEqual(summary.average_rating, 10 / 3)
        self.assertEqual(summary.high_rated, 2)
        self.assertEqual(summary.low_rated, 1)
        self.assertEqual(summary.rating_counts, {1: 1, 2: 0, 3: 0, 4: 1, 5: 1})


class VectorStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dataframe = pd.DataFrame(
            {
                "Title": ["Great crust", "Slow service"],
                "Date": ["2024-01-10", "2024-02-20"],
                "Rating": [5, 2],
                "Review": ["Crisp and flavorful.", "Our order arrived late."],
            }
        )

    def test_recovers_after_failed_real_chroma_initialization(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "chroma"

            with self.assertRaisesRegex(RuntimeError, "simulated embedding failure"):
                create_vector_store(
                    self.dataframe,
                    database_path=database_path,
                    collection_name="recovery_test",
                    embeddings=FailingEmbeddings(),
                )

            self.assertTrue(database_path.exists())

            embeddings = DeterministicEmbeddings()
            store = create_vector_store(
                self.dataframe,
                database_path=database_path,
                collection_name="recovery_test",
                embeddings=embeddings,
            )
            self.assertEqual(index_count(store), 2)
            self.assertEqual(len(embeddings.document_batches), 1)

            second_embeddings = DeterministicEmbeddings()
            second_store = create_vector_store(
                self.dataframe,
                database_path=database_path,
                collection_name="recovery_test",
                embeddings=second_embeddings,
            )
            self.assertEqual(index_count(second_store), 2)
            self.assertEqual(second_embeddings.document_batches, [])

    def test_adds_only_rows_missing_from_partial_collection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "chroma"
            first_embeddings = DeterministicEmbeddings()
            create_vector_store(
                self.dataframe.iloc[:1],
                database_path=database_path,
                collection_name="partial_test",
                embeddings=first_embeddings,
            )

            second_embeddings = DeterministicEmbeddings()
            store = create_vector_store(
                self.dataframe,
                database_path=database_path,
                collection_name="partial_test",
                embeddings=second_embeddings,
            )

            self.assertEqual(index_count(store), 2)
            self.assertEqual(len(second_embeddings.document_batches), 1)
            self.assertEqual(len(second_embeddings.document_batches[0]), 1)

    def test_document_ids_are_stable_when_rows_are_reordered(self) -> None:
        normalized = load_reviews(self.dataframe)
        _, original_ids = _documents_and_ids(normalized)
        _, reordered_ids = _documents_and_ids(
            normalized.iloc[::-1].reset_index(drop=True)
        )

        self.assertEqual(set(original_ids), set(reordered_ids))
        self.assertTrue(all(item_id.startswith("review_") for item_id in original_ids))

    def test_reconciles_changed_and_deleted_reviews(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "chroma"
            first = create_vector_store(
                self.dataframe,
                database_path=database_path,
                collection_name="reconciliation_test",
                embeddings=DeterministicEmbeddings(),
            )
            first_ids = set(first.get(include=[])["ids"])

            replacement = self.dataframe.iloc[[0]].copy()
            replacement.loc[replacement.index[0], "Review"] = "Updated crisp crust."
            second = create_vector_store(
                replacement,
                database_path=database_path,
                collection_name="reconciliation_test",
                embeddings=DeterministicEmbeddings(),
            )
            second_ids = set(second.get(include=[])["ids"])

            self.assertEqual(index_count(second), 1)
            self.assertTrue(first_ids.isdisjoint(second_ids))

    def test_dataset_storage_is_derived_and_isolated(self) -> None:
        normalized = load_reviews(self.dataframe)
        changed = normalized.copy()
        changed.loc[0, "Review"] = "Different source content"

        first_digest = dataset_fingerprint(normalized)
        second_digest = dataset_fingerprint(changed)
        first_database, first_collection = dataset_storage(normalized)
        second_database, second_collection = dataset_storage(changed)

        self.assertNotEqual(first_digest, second_digest)
        self.assertNotEqual(first_database, second_database)
        self.assertNotEqual(first_collection, second_collection)
        self.assertIn(first_digest, str(first_database))
        self.assertTrue(first_collection.startswith("reviews_"))

    def test_filters_semantic_results_by_rating_and_date(self) -> None:
        results = [
            (
                Document(
                    page_content="Excellent pizza",
                    metadata={"rating": 5, "date": "2024-03-10"},
                    id="a",
                ),
                0.1,
            ),
            (
                Document(
                    page_content="Old positive review",
                    metadata={"rating": 4, "date": "2024-01-01"},
                    id="b",
                ),
                0.2,
            ),
            (
                Document(
                    page_content="Recent complaint",
                    metadata={"rating": 2, "date": "2024-03-15"},
                    id="c",
                ),
                0.3,
            ),
        ]
        store = FakeVectorStore(results)

        matches = search_reviews(
            store,
            "pizza",
            limit=5,
            min_rating=4,
            max_rating=5,
            start_date=date(2024, 2, 1),
            end_date=date(2024, 3, 31),
            retrieval_mode="semantic",
        )

        self.assertEqual([match.document.id for match in matches], ["a"])
        # Filters oversample (5 x 4) but stop as soon as the collection is exhausted.
        self.assertEqual(store.requested, [20])


class BoundedSearchTest(unittest.TestCase):
    def test_unfiltered_search_requests_only_the_limit(self) -> None:
        store = FakeVectorStore(_ranked_reviews(500))

        matches = search_reviews(store, "pizza", limit=5, retrieval_mode="semantic")

        self.assertEqual(
            [match.document.id for match in matches], ["r0", "r1", "r2", "r3", "r4"]
        )
        self.assertEqual(store.requested, [5])
        self.assertEqual(
            store.get_calls, 0, "search must not list the whole collection"
        )

    def test_filtered_search_widens_only_until_enough_reviews_pass(self) -> None:
        store = FakeVectorStore(_ranked_reviews(500))

        matches = search_reviews(
            store, "pizza", limit=5, min_rating=5, retrieval_mode="semantic"
        )

        self.assertEqual(
            [match.document.id for match in matches], ["r4", "r9", "r14", "r19", "r24"]
        )
        # The first 20 ranked reviews hold only four 5-star reviews, so it widens once.
        self.assertEqual(store.requested, [20, 80])

    def test_sparse_filters_keep_widening_to_the_end_of_the_collection(self) -> None:
        store = FakeVectorStore(_ranked_reviews(300))

        matches = search_reviews(
            store,
            "pizza",
            limit=5,
            min_rating=5,
            start_date=date(2024, 12, 1),
            sentiments=["negative"],
            retrieval_mode="semantic",
        )

        self.assertEqual(store.requested, [20, 80, 320])
        self.assertEqual(
            [match.document.id for match in matches],
            _full_scan(
                _ranked_reviews(300),
                5,
                min_rating=5,
                start_date=date(2024, 12, 1),
                sentiments=["negative"],
            ),
        )

    def test_bounded_search_matches_a_full_scan_for_every_filter_mix(self) -> None:
        reviews = _ranked_reviews(240)
        filter_sets: list[dict[str, object]] = [
            {},
            {"min_rating": 4},
            {"max_rating": 1},
            {"min_rating": 2, "max_rating": 3},
            {"start_date": date(2024, 6, 1)},
            {"end_date": date(2024, 2, 15)},
            {"sentiments": ["negative"]},
            {
                "min_rating": 5,
                "sentiments": ["negative"],
                "start_date": date(2024, 10, 1),
            },
            {"restaurants": ["Nowhere"]},
        ]
        for filters in filter_sets:
            for limit in (1, 5, 12):
                with self.subTest(filters=filters, limit=limit):
                    store = FakeVectorStore(reviews)
                    matches = search_reviews(  # type: ignore[arg-type]
                        store,
                        "pizza",
                        limit=limit,
                        retrieval_mode="semantic",
                        **filters,
                    )
                    self.assertEqual(
                        [match.document.id for match in matches],
                        _full_scan(reviews, limit, **filters),
                    )

    def test_empty_store_returns_no_matches(self) -> None:
        store = FakeVectorStore([])

        self.assertEqual(
            search_reviews(
                store, "pizza", limit=5, min_rating=4, retrieval_mode="semantic"
            ),
            [],
        )
        self.assertEqual(store.requested, [20])


class HybridVectorStore:
    """Semantic ranking differs from keyword ranking; documents served scrambled."""

    def __init__(self, *, cashew_rating: int = 5) -> None:
        self.general = Document(
            page_content="Pizza with a pleasant crust and friendly service.",
            metadata={"source_id": "general", "rating": 5},
            id="general",
        )
        self.cashew = Document(
            page_content="The cashew cheese pizza melts beautifully.",
            metadata={"source_id": "cashew", "rating": cashew_rating},
            id="cashew",
        )
        self.cheese = Document(
            page_content="Regular cheese pizza is rich and creamy.",
            metadata={"source_id": "cheese", "rating": 5},
            id="cheese",
        )
        self.service = Document(
            page_content="The waiter recommended the house pizza.",
            metadata={"source_id": "service", "rating": 5},
            id="service",
        )
        self.semantic_ranked = [
            (self.general, 0.1),
            (self.cashew, 0.2),
            (self.cheese, 0.3),
            (self.service, 0.4),
        ]
        self.documents = [self.cheese, self.service, self.general, self.cashew]
        self.requested: list[int] = []
        self.document_get_calls = 0

    def get(self, *, include: list[str]) -> dict[str, list[object]]:
        if "documents" in include:
            self.document_get_calls += 1
            return {
                "ids": [document.id for document in self.documents],
                "documents": [document.page_content for document in self.documents],
                "metadatas": [document.metadata for document in self.documents],
            }
        return {"ids": [document.id for document in self.documents]}

    def similarity_search_with_score(
        self, query: str, *, k: int
    ) -> list[tuple[Document, float]]:
        del query
        self.requested.append(k)
        return self.semantic_ranked[:k]


class HybridSearchTest(unittest.TestCase):
    def test_hybrid_fuses_semantic_and_keyword_rankings(self) -> None:
        store = HybridVectorStore()

        matches = search_reviews(store, "cashew cheese", limit=3)

        self.assertEqual(
            [match.document.id for match in matches],
            ["cashew", "cheese", "general"],
        )
        scores = [match.score for match in matches]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_bm25_mode_ranks_by_keyword_overlap_only(self) -> None:
        store = HybridVectorStore()

        matches = search_reviews(store, "cashew cheese", limit=5, retrieval_mode="bm25")

        self.assertEqual([match.document.id for match in matches], ["cashew", "cheese"])
        self.assertEqual(store.requested, [])

    def test_hybrid_applies_filters_to_both_candidate_pools(self) -> None:
        store = HybridVectorStore(cashew_rating=2)

        matches = search_reviews(
            store, "cashew cheese", limit=5, min_rating=5, retrieval_mode="hybrid"
        )

        ids = [match.document.id for match in matches]
        self.assertNotIn("cashew", ids)
        self.assertEqual(ids[0], "cheese")

    def test_hybrid_index_is_built_once_per_store_contents(self) -> None:
        store = HybridVectorStore()

        search_reviews(store, "cashew cheese", limit=3, retrieval_mode="hybrid")
        search_reviews(store, "cashew cheese", limit=3, retrieval_mode="hybrid")

        self.assertEqual(store.document_get_calls, 1)
        self.assertEqual(store.requested, [50, 50])

    def test_hybrid_falls_back_to_semantic_without_document_text(self) -> None:
        store = FakeVectorStore(_ranked_reviews(3))

        matches = search_reviews(store, "pizza", limit=2)

        self.assertEqual([match.document.id for match in matches], ["r0", "r1"])
        self.assertEqual(store.requested, [2])

    def test_unknown_retrieval_mode_is_rejected(self) -> None:
        store = HybridVectorStore()

        with self.assertRaisesRegex(ValueError, "retrieval_mode"):
            search_reviews(store, "pizza", retrieval_mode="yaml")


if __name__ == "__main__":
    unittest.main()
