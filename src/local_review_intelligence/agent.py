import json
import os
import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from langchain_core.documents import Document
from langchain_ollama.llms import OllamaLLM

from local_review_intelligence.ollama_health import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_OLLAMA_HOST,
)
from local_review_intelligence.vector import (
    DEFAULT_RETRIEVAL_MODE,
    RETRIEVAL_MODES,
    ReviewMatch,
    search_reviews,
)

NO_MATCH_MESSAGE = (
    "I could not find any reviews matching the current question and filters."
)
CITATION_VALIDATION_MESSAGE = (
    "I could not produce an answer with citations that match the retrieved reviews."
)
CITATION_PATTERN = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_-]*)\]")
INSUFFICIENT_EVIDENCE_TOKEN = "INSUFFICIENT_EVIDENCE"
REPAIRABLE_FAILURE_REASONS = frozenset(
    {
        "clean_abstention",
        "invalid_structured_output",
        "missing_citations",
        "out_of_range_citation",
        "unknown_citation",
    }
)
# "text": the model writes prose with [n] citations (the original behaviour).
# "json": the model must return JSON matching a schema built for each question, so
# every point carries at least one citation and only supplied numbers are allowed.
# JSON is the default: on the 30-case benchmark it answered 24/25 answerable cases
# first-try with no citation failures, vs 21/25 and 19 repair attempts in text mode.
ANSWER_FORMATS = ("text", "json")
DEFAULT_ANSWER_FORMAT = os.getenv("ANSWER_FORMAT", "json")

ANSWER_PROMPT = """You are a review analyst.
Answer the question using only the supplied reviews. Do not add facts that are not present.
When evidence is mixed or limited, say so clearly. Every factual claim must cite one or more
retrieved evidence numbers exactly as shown, for example [1]. Never cite an evidence number
that is not supplied. Source IDs are validation metadata; do not copy them into the answer.
Answer when at least one supplied review directly addresses any part of the question; partial
or conflicting evidence does not by itself mean that evidence is insufficient.
If the supplied reviews do not answer the question, reply exactly INSUFFICIENT_EVIDENCE.

Question:
{question}

Supplied review records:
{context}

Answer:
"""

REPAIR_PROMPT = """You are a review analyst correcting a response that could not be accepted.
Re-evaluate the question against the supplied reviews. Answer when at least one supplied review
directly addresses any part of the question, even when evidence is partial or conflicting. State
those limits rather than abstaining. Use only supplied facts, and cite every factual claim with
one or more supplied evidence numbers such as [1]. Never cite an unsupplied number or source ID.
If no supplied review addresses the question, reply exactly INSUFFICIENT_EVIDENCE. Never include
that control token alongside an answer.

Question:
{question}

Supplied review records:
{context}

Corrected answer:
"""

STRUCTURED_ANSWER_PROMPT = """You are a review analyst.
Answer the question using only the supplied reviews. Do not add facts that are not present.
When evidence is mixed or limited, say so clearly in the points.
Answer when at least one supplied review directly addresses any part of the question; partial
or conflicting evidence does not by itself mean that evidence is insufficient.

Return JSON only, in this shape:
{{"status": "answer", "points": [{{"text": "one claim", "citations": [1]}}]}}
Each point is one claim in plain words, without citation markers in its text, and lists the
numbers of the supplied reviews that support it. If no supplied review addresses the
question, return {{"status": "insufficient_evidence", "points": []}}.

Question:
{question}

Supplied review records:
{context}
"""

STRUCTURED_REPAIR_PROMPT = """You are a review analyst correcting a response that could not be accepted.
Re-evaluate the question against the supplied reviews. Answer when at least one supplied review
directly addresses any part of the question, even when evidence is partial or conflicting. State
those limits in the points rather than abstaining. Use only supplied facts.

Return JSON only, in this shape:
{{"status": "answer", "points": [{{"text": "one claim", "citations": [1]}}]}}
Every point must cite at least one supplied review number. If no supplied review addresses the
question, return {{"status": "insufficient_evidence", "points": []}}.

Question:
{question}

Supplied review records:
{context}
"""


@dataclass(frozen=True)
class CitedReview:
    citation_number: int
    document: Document
    score: float


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    sources: tuple[CitedReview, ...]
    retrieved_source_ids: tuple[str, ...] = ()
    abstained: bool = False
    raw_response: str = ""
    repair_response: str | None = None
    initial_failure_reason: str | None = None
    failure_reason: str | None = None
    repair_attempted: bool = False
    answer_format: str = DEFAULT_ANSWER_FORMAT
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE


def create_chat_model(
    *,
    model: str = DEFAULT_CHAT_MODEL,
    base_url: str = DEFAULT_OLLAMA_HOST,
) -> OllamaLLM:
    return OllamaLLM(model=model, base_url=base_url, temperature=0)


def _format_context(matches: list[ReviewMatch]) -> str:
    sections: list[str] = []
    labels = (
        ("rating", "Rating"),
        ("date", "Date"),
        ("sentiment", "Sentiment"),
        ("restaurant", "Restaurant"),
        ("country", "Country"),
    )
    for evidence_number, match in enumerate(matches, start=1):
        metadata = match.document.metadata
        source_id = str(metadata.get("source_id") or match.document.id or "")
        if not source_id:
            raise ValueError("retrieved review is missing a source ID")
        lines = [f"[{evidence_number}]", f"Source ID: {source_id}"]
        for key, label in labels:
            value = metadata.get(key)
            if value is not None:
                suffix = "/5" if key == "rating" else ""
                lines.append(f"{label}: {value}{suffix}")
        lines.append(match.document.page_content)
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _remove_standalone_control_token(answer: str) -> str | None:
    if INSUFFICIENT_EVIDENCE_TOKEN not in answer:
        return answer
    retained_lines: list[str] = []
    for line in answer.splitlines():
        if line.strip() == INSUFFICIENT_EVIDENCE_TOKEN:
            continue
        if INSUFFICIENT_EVIDENCE_TOKEN in line:
            return None
        retained_lines.append(line)
    return "\n".join(retained_lines).strip()


def _validate_and_number_citations(
    answer: str,
    matches: list[ReviewMatch],
) -> tuple[tuple[str, tuple[CitedReview, ...]] | None, str | None]:
    retrieved: dict[str, ReviewMatch] = {}
    evidence_aliases: dict[str, str] = {}
    for evidence_number, match in enumerate(matches, start=1):
        source_id = str(
            match.document.metadata.get("source_id") or match.document.id or ""
        )
        if not source_id:
            return None, "retrieved_source_missing_id"
        retrieved[source_id] = match
        evidence_aliases[str(evidence_number)] = source_id

    cited_tokens = CITATION_PATTERN.findall(answer)
    if not cited_tokens:
        return None, "missing_citations"

    resolved_ids: list[str] = []
    for token in cited_tokens:
        source_id = evidence_aliases.get(token, token)
        if source_id not in retrieved:
            reason = "out_of_range_citation" if token.isdigit() else "unknown_citation"
            return None, reason
        resolved_ids.append(source_id)

    ordered_ids = list(dict.fromkeys(resolved_ids))
    citation_numbers = {
        source_id: number for number, source_id in enumerate(ordered_ids, start=1)
    }
    numbered_answer = CITATION_PATTERN.sub(
        lambda match: (
            f"[{citation_numbers[evidence_aliases.get(match.group(1), match.group(1))]}]"
        ),
        answer,
    )
    sources = tuple(
        CitedReview(
            citation_number=citation_numbers[source_id],
            document=retrieved[source_id].document,
            score=retrieved[source_id].score,
        )
        for source_id in ordered_ids
    )
    return (numbered_answer, sources), None


def _evaluate_model_response(
    response: str,
    matches: list[ReviewMatch],
) -> tuple[tuple[str, tuple[CitedReview, ...]] | None, str | None]:
    normalized = response.strip()
    if normalized == INSUFFICIENT_EVIDENCE_TOKEN:
        return None, "clean_abstention"
    normalized_without_control = _remove_standalone_control_token(normalized)
    if normalized_without_control is None:
        return None, "embedded_control_token"
    if not normalized_without_control:
        return None, "invalid_remainder"
    return _validate_and_number_citations(normalized_without_control, matches)


def answer_schema(evidence_count: int) -> dict[str, Any]:
    """JSON schema for one question: citations may only be the supplied numbers."""
    return {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["answer", "insufficient_evidence"]},
            "points": {
                "type": "array",
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "minLength": 1},
                        "citations": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "integer",
                                "enum": list(range(1, evidence_count + 1)),
                            },
                        },
                    },
                    "required": ["text", "citations"],
                },
            },
        },
        "required": ["status", "points"],
    }


def _compose_structured_answer(response: str) -> tuple[str | None, str | None]:
    """Turn a structured reply into prose with [n] markers, or name why it fails."""
    try:
        payload = json.loads(response)
    except (TypeError, ValueError):
        return None, "invalid_structured_output"
    if not isinstance(payload, dict):
        return None, "invalid_structured_output"
    status = payload.get("status")
    points = payload.get("points")
    if status not in {"answer", "insufficient_evidence"} or not isinstance(
        points, list
    ):
        return None, "invalid_structured_output"
    if status == "insufficient_evidence":
        # Abstaining while also making claims is the same conflict as the text
        # control token appearing beside an answer.
        return (
            (None, "clean_abstention")
            if not points
            else (None, "embedded_control_token")
        )
    if not points:
        return None, "missing_citations"

    lines: list[str] = []
    for point in points:
        if not isinstance(point, dict):
            return None, "invalid_structured_output"
        text = point.get("text")
        citations = point.get("citations")
        if not isinstance(text, str) or not isinstance(citations, list):
            return None, "invalid_structured_output"
        if not text.strip():
            return None, "invalid_structured_output"
        if not citations:
            return None, "missing_citations"
        if not all(
            isinstance(number, int) and not isinstance(number, bool)
            for number in citations
        ):
            return None, "invalid_structured_output"
        markers = "".join(f"[{number}]" for number in dict.fromkeys(citations))
        lines.append(f"{text.strip()} {markers}")
    if len(lines) == 1:
        return lines[0], None
    return "\n".join(f"- {line}" for line in lines), None


def _evaluate_answer(
    response: str,
    matches: list[ReviewMatch],
    answer_format: str,
) -> tuple[tuple[str, tuple[CitedReview, ...]] | None, str | None]:
    if answer_format == "json":
        composed, reason = _compose_structured_answer(response)
        if composed is None:
            return None, reason
        return _validate_and_number_citations(composed, matches)
    return _evaluate_model_response(response, matches)


def _invoke(
    answer_model: Any,
    prompt: str,
    *,
    answer_format: str,
    evidence_count: int,
) -> str:
    if answer_format == "json":
        return _response_text(
            answer_model.invoke(prompt, format=answer_schema(evidence_count))
        )
    return _response_text(answer_model.invoke(prompt))


def _response_text(response: Any) -> str:
    return str(response.content if hasattr(response, "content") else response)


def answer_question(
    question: str,
    *,
    vector_store: Any,
    model: Any | None = None,
    limit: int = 5,
    min_rating: int | None = None,
    max_rating: int | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    sentiments: tuple[str, ...] | list[str] = (),
    restaurants: tuple[str, ...] | list[str] = (),
    countries: tuple[str, ...] | list[str] = (),
    chat_model: str = DEFAULT_CHAT_MODEL,
    ollama_host: str = DEFAULT_OLLAMA_HOST,
    answer_format: str = DEFAULT_ANSWER_FORMAT,
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE,
) -> AnswerResult:
    """Retrieve filtered evidence and produce a cited, grounded answer."""
    normalized_question = question.strip()
    if not normalized_question:
        raise ValueError("question cannot be empty")
    if answer_format not in ANSWER_FORMATS:
        raise ValueError(f"answer_format must be one of {', '.join(ANSWER_FORMATS)}")
    if retrieval_mode not in RETRIEVAL_MODES:
        raise ValueError(f"retrieval_mode must be one of {', '.join(RETRIEVAL_MODES)}")

    matches = search_reviews(
        vector_store,
        normalized_question,
        limit=limit,
        min_rating=min_rating,
        max_rating=max_rating,
        start_date=start_date,
        end_date=end_date,
        sentiments=sentiments,
        restaurants=restaurants,
        countries=countries,
        retrieval_mode=retrieval_mode,
    )
    if not matches:
        return AnswerResult(
            answer=NO_MATCH_MESSAGE,
            sources=(),
            failure_reason="empty_retrieval",
            answer_format=answer_format,
            retrieval_mode=retrieval_mode,
        )

    retrieved_source_ids = tuple(
        str(match.document.metadata.get("source_id") or match.document.id or "")
        for match in matches
    )
    if any(not source_id for source_id in retrieved_source_ids):
        return AnswerResult(
            answer=CITATION_VALIDATION_MESSAGE,
            sources=(),
            failure_reason="retrieved_source_missing_id",
            answer_format=answer_format,
            retrieval_mode=retrieval_mode,
        )

    answer_model = model or create_chat_model(model=chat_model, base_url=ollama_host)
    context = _format_context(matches)
    structured = answer_format == "json"
    prompt = (STRUCTURED_ANSWER_PROMPT if structured else ANSWER_PROMPT).format(
        question=normalized_question,
        context=context,
    )
    raw_response = _invoke(
        answer_model,
        prompt,
        answer_format=answer_format,
        evidence_count=len(matches),
    )
    validated, initial_failure_reason = _evaluate_answer(
        raw_response, matches, answer_format
    )
    if validated is not None:
        validated_answer, sources = validated
        return AnswerResult(
            answer=validated_answer,
            sources=sources,
            retrieved_source_ids=retrieved_source_ids,
            answer_format=answer_format,
            retrieval_mode=retrieval_mode,
            raw_response=raw_response,
        )

    if initial_failure_reason not in REPAIRABLE_FAILURE_REASONS:
        return AnswerResult(
            answer=CITATION_VALIDATION_MESSAGE,
            sources=(),
            retrieved_source_ids=retrieved_source_ids,
            answer_format=answer_format,
            retrieval_mode=retrieval_mode,
            raw_response=raw_response,
            failure_reason=initial_failure_reason,
        )

    repair_prompt = (STRUCTURED_REPAIR_PROMPT if structured else REPAIR_PROMPT).format(
        question=normalized_question,
        context=context,
    )
    repair_response = _invoke(
        answer_model,
        repair_prompt,
        answer_format=answer_format,
        evidence_count=len(matches),
    )
    repaired, repair_failure_reason = _evaluate_answer(
        repair_response, matches, answer_format
    )
    if repaired is not None:
        repaired_answer, sources = repaired
        return AnswerResult(
            answer=repaired_answer,
            sources=sources,
            retrieved_source_ids=retrieved_source_ids,
            answer_format=answer_format,
            retrieval_mode=retrieval_mode,
            raw_response=raw_response,
            repair_response=repair_response,
            initial_failure_reason=initial_failure_reason,
            repair_attempted=True,
        )

    if (
        initial_failure_reason == "clean_abstention"
        or repair_failure_reason == "clean_abstention"
    ):
        return AnswerResult(
            answer=NO_MATCH_MESSAGE,
            sources=(),
            retrieved_source_ids=retrieved_source_ids,
            answer_format=answer_format,
            retrieval_mode=retrieval_mode,
            abstained=True,
            raw_response=raw_response,
            repair_response=repair_response,
            initial_failure_reason=initial_failure_reason,
            failure_reason=repair_failure_reason,
            repair_attempted=True,
        )

    return AnswerResult(
        answer=CITATION_VALIDATION_MESSAGE,
        sources=(),
        retrieved_source_ids=retrieved_source_ids,
        answer_format=answer_format,
        retrieval_mode=retrieval_mode,
        raw_response=raw_response,
        repair_response=repair_response,
        initial_failure_reason=initial_failure_reason,
        failure_reason=repair_failure_reason,
        repair_attempted=True,
    )
