"""Guards the committed 30-case report that the site quotes.

These checks run in CI so a later edit cannot quietly lower a published number
or slip a flagged run back in. They guard the committed artifact, not a live
re-run: the benchmark needs a local Ollama with llama3.2 and mxbai-embed-large.
"""

import json
import unittest
from pathlib import Path

REPORT_PATH = (
    Path(__file__).resolve().parents[1]
    / "evaluation"
    / "results"
    / "v0.2.0-d575b91-ollama-0.40.25"
    / "evaluation-report.json"
)


class PublishedEvaluationReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    def test_the_report_comes_from_a_clean_tree(self) -> None:
        provenance = self.report["provenance"]
        self.assertFalse(provenance["git_dirty"])
        self.assertTrue(provenance["git_commit"].startswith("d575b91"))

    def test_retrieval_recall_does_not_drop(self) -> None:
        results = self.report["results"]
        self.assertGreaterEqual(results["hybrid_retrieval"]["recall_at_k"], 0.90)
        self.assertGreaterEqual(results["semantic_retrieval"]["recall_at_k"], 0.90)
        self.assertGreaterEqual(results["bm25_baseline"]["recall_at_k"], 0.75)

    def test_answer_metrics_do_not_drop(self) -> None:
        rag = self.report["results"]["rag"]
        self.assertEqual(rag["case_count"], 30)
        self.assertGreaterEqual(rag["answer_success_rate"], 0.92)
        self.assertGreaterEqual(rag["citation_validity"], 0.92)
        self.assertGreaterEqual(rag["expected_action_accuracy"], 0.93)
        self.assertGreaterEqual(rag["reference_term_support_proxy"], 0.78)
        self.assertEqual(rag["abstention_recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
