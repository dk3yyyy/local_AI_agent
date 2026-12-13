import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from httpx import HTTPError

from local_review_intelligence.cli import _safe_endpoint, build_parser, main, run
from local_review_intelligence.evaluation import (
    EvaluationCase,
    EvaluationMetrics,
    EvaluationObservation,
    RetrievalMetrics,
)
from local_review_intelligence.ollama_health import OllamaHealth


class EvaluationCLIReportTest(unittest.TestCase):
    def test_evaluate_parser_accepts_report_directory(self) -> None:
        arguments = build_parser().parse_args(
            ["evaluate", "--report-dir", "docs/evaluation"]
        )

        self.assertEqual(arguments.report_dir, Path("docs/evaluation"))
        self.assertFalse(arguments.include_raw_responses)

        opted_in = build_parser().parse_args(["evaluate", "--include-raw-responses"])
        self.assertTrue(opted_in.include_raw_responses)

    def test_answer_format_defaults_to_json_and_accepts_text(self) -> None:
        for command in (["evaluate"], ["ask", "Is the crust crisp?"], ["chat"]):
            with self.subTest(command=command[0]):
                self.assertEqual(
                    build_parser().parse_args(command).answer_format, "json"
                )
                text = build_parser().parse_args([*command, "--answer-format", "text"])
                self.assertEqual(text.answer_format, "text")
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            build_parser().parse_args(["evaluate", "--answer-format", "yaml"])

    def test_retrieval_mode_defaults_to_hybrid_and_accepts_semantic(self) -> None:
        for command in (["evaluate"], ["ask", "Is the crust crisp?"], ["chat"]):
            with self.subTest(command=command[0]):
                self.assertEqual(
                    build_parser().parse_args(command).retrieval_mode, "hybrid"
                )
                semantic = build_parser().parse_args(
                    [*command, "--retrieval-mode", "semantic"]
                )
                self.assertEqual(semantic.retrieval_mode, "semantic")
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            build_parser().parse_args(["evaluate", "--retrieval-mode", "yaml"])

    def test_safe_endpoint_removes_credentials_query_and_fragment(self) -> None:
        endpoint = _safe_endpoint(
            "https://user:secret@example.com:11434/api?token=x#part"
        )

        self.assertEqual(endpoint, "https://example.com:11434/api")

    def test_evaluate_writes_json_and_markdown_reports(self) -> None:
        case = EvaluationCase(
            case_id="answer",
            question="Is it crisp?",
            relevant_titles=("Crisp",),
            reference_facts=(),
            category="quality",
        )
        observation = EvaluationObservation(
            case_id="answer",
            relevant_source_ids=frozenset({"a"}),
            retrieved_source_ids=("a",),
            cited_source_ids=("a",),
            cited_text="crisp",
            answer="It is crisp [1].",
            abstained=False,
            raw_model_response="private source-derived text",
            repair_model_response="private repair text",
        )
        rag_metrics = EvaluationMetrics(1.0, 1.0, 1.0, 1.0, 1)
        retrieval_metrics = RetrievalMetrics(1.0, 1.0, 1.0, 1, 5)
        health = OllamaHealth(True, ("chat:latest", "embed:latest"), ())

        with tempfile.TemporaryDirectory() as directory:
            report_dir = Path(directory) / "evaluation"
            arguments = build_parser().parse_args(
                [
                    "evaluate",
                    "--chat-model",
                    "chat",
                    "--embedding-model",
                    "embed",
                    "--report-dir",
                    str(report_dir),
                ]
            )
            with (
                patch(
                    "local_review_intelligence.cli.load_reviews",
                    return_value=[object()],
                ),
                patch(
                    "local_review_intelligence.cli._health_for_arguments",
                    return_value=health,
                ),
                patch(
                    "local_review_intelligence.cli._create_runtime",
                    return_value=(object(), object()),
                ),
                patch(
                    "local_review_intelligence.cli.load_evaluation_cases",
                    return_value=(case,),
                ),
                patch(
                    "local_review_intelligence.cli.run_rag_evaluation",
                    return_value=(rag_metrics, (observation,)),
                ),
                patch(
                    "local_review_intelligence.cli.run_bm25_baseline",
                    return_value=(retrieval_metrics, (observation,)),
                ),
                patch(
                    "local_review_intelligence.cli.run_retrieval_baseline",
                    return_value=(retrieval_metrics, (observation,)),
                ),
                patch(
                    "local_review_intelligence.cli.model_metadata",
                    return_value={
                        "chat": {
                            "resolved_name": "chat:latest",
                            "digest": "sha256:chat",
                            "size": 1,
                            "modified_at": None,
                        },
                        "embed": {
                            "resolved_name": "embed:latest",
                            "digest": "sha256:embed",
                            "size": 2,
                            "modified_at": None,
                        },
                    },
                ),
                patch(
                    "local_review_intelligence.cli.ollama_version",
                    return_value="0.32.5",
                ),
            ):
                exit_code = run(arguments)
                opted_in_dir = Path(directory) / "evaluation-with-raw"
                opted_in_arguments = build_parser().parse_args(
                    [
                        "evaluate",
                        "--chat-model",
                        "chat",
                        "--embedding-model",
                        "embed",
                        "--report-dir",
                        str(opted_in_dir),
                        "--include-raw-responses",
                    ]
                )
                opted_in_exit_code = run(opted_in_arguments)

            payload = json.loads(
                (report_dir / "evaluation-report.json").read_text(encoding="utf-8")
            )
            markdown = (report_dir / "README.md").read_text(encoding="utf-8")
            opted_in_payload = json.loads(
                (opted_in_dir / "evaluation-report.json").read_text(encoding="utf-8")
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(opted_in_exit_code, 0)
        self.assertEqual(
            payload["configuration"]["models"]["chat"]["digest"], "sha256:chat"
        )
        self.assertEqual(payload["configuration"]["ollama_version"], "0.32.5")
        self.assertEqual(payload["results"]["semantic_retrieval"]["mrr_at_k"], 1.0)
        self.assertNotIn("raw_model_response", payload["observations"]["rag"][0])
        self.assertNotIn("repair_model_response", payload["observations"]["rag"][0])
        self.assertEqual(
            opted_in_payload["observations"]["rag"][0]["raw_model_response"],
            "private source-derived text",
        )
        self.assertEqual(
            opted_in_payload["observations"]["rag"][0]["repair_model_response"],
            "private repair text",
        )
        self.assertIn("Retrieval comparison", markdown)
        self.assertEqual(payload["configuration"]["answer_format"], "json")
        self.assertEqual(payload["configuration"]["retrieval_mode"], "hybrid")
        self.assertEqual(payload["results"]["hybrid_retrieval"]["recall_at_k"], 1.0)
        self.assertEqual(payload["schema_version"], 4)
        self.assertIn("Hybrid (semantic + BM25)", markdown)
        self.assertIn("first_attempt_answer_count", payload["diagnostics"])
        self.assertIn("Answer format: `json`", markdown)
        self.assertIn("Answered on the first attempt:", markdown)

    def test_evaluate_reports_late_ollama_provenance_failures(self) -> None:
        case = EvaluationCase(
            case_id="answer",
            question="Is it crisp?",
            relevant_titles=("Crisp",),
            reference_facts=(),
            category="quality",
        )
        observation = EvaluationObservation(
            case_id="answer",
            relevant_source_ids=frozenset({"a"}),
            retrieved_source_ids=("a",),
            cited_source_ids=("a",),
            cited_text="crisp",
            answer="It is crisp [1].",
            abstained=False,
        )
        rag_metrics = EvaluationMetrics(1.0, 1.0, 1.0, 1.0, 1)
        retrieval_metrics = RetrievalMetrics(1.0, 1.0, 1.0, 1, 5)
        health = OllamaHealth(True, ("chat:latest", "embed:latest"), ())
        failures = (
            ("ollama_version", HTTPError("Ollama stopped")),
            ("model_metadata", OSError("Ollama stopped")),
        )

        for target, error in failures:
            with (
                self.subTest(target=target),
                tempfile.TemporaryDirectory() as directory,
            ):
                report_dir = Path(directory) / "evaluation"
                stderr = StringIO()
                stdout = StringIO()
                patches = {
                    "ollama_version": patch(
                        "local_review_intelligence.cli.ollama_version",
                        return_value="0.32.5",
                    ),
                    "model_metadata": patch(
                        "local_review_intelligence.cli.model_metadata", return_value={}
                    ),
                }
                patches[target] = patch(
                    f"local_review_intelligence.cli.{target}", side_effect=error
                )
                with (
                    patch(
                        "local_review_intelligence.cli.load_reviews",
                        return_value=[object()],
                    ),
                    patch(
                        "local_review_intelligence.cli._health_for_arguments",
                        return_value=health,
                    ),
                    patch(
                        "local_review_intelligence.cli._create_runtime",
                        return_value=(object(), object()),
                    ),
                    patch(
                        "local_review_intelligence.cli.load_evaluation_cases",
                        return_value=(case,),
                    ),
                    patch(
                        "local_review_intelligence.cli.run_rag_evaluation",
                        return_value=(rag_metrics, (observation,)),
                    ),
                    patch(
                        "local_review_intelligence.cli.run_bm25_baseline",
                        return_value=(retrieval_metrics, (observation,)),
                    ),
                    patch(
                        "local_review_intelligence.cli.run_retrieval_baseline",
                        return_value=(retrieval_metrics, (observation,)),
                    ),
                    patches["ollama_version"],
                    patches["model_metadata"],
                    redirect_stderr(stderr),
                    redirect_stdout(stdout),
                    self.assertRaises(SystemExit) as raised,
                ):
                    main(["evaluate", "--report-dir", str(report_dir)])

                self.assertEqual(raised.exception.code, 2)
                self.assertIn(
                    "could not collect Ollama report metadata", stderr.getvalue()
                )
                self.assertNotIn("Traceback", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
