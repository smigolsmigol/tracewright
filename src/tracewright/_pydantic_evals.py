"""Adapter from normalized ``TraceRow`` records to ``pydantic_evals.Dataset``.

Pydantic Evals owns evaluation and reporting. Tracewright owns only capture,
normalization, and deterministic case construction.

Usage:

    from tracewright import to_pydantic_evals_dataset
    from pydantic_evals.evaluators import LLMJudge, Equals

    dataset = to_pydantic_evals_dataset(
        "traces.jsonl",
        evaluators=(Equals(), LLMJudge(rubric="answer is correct")),
    )
    report = await dataset.evaluate(my_candidate_fn)

The candidate fn that pydantic-evals expects is `(inputs) -> output`. We map
TraceRow.prompt to inputs and TraceRow.output to expected_output. TraceRow itself
lands in case.metadata so evaluators can read system_prompt, model, tokens, etc.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

try:
    from pydantic_evals import Case, Dataset
    from pydantic_evals.evaluators import Evaluator
except ImportError as e:
    raise ImportError(
        "tracewright.to_pydantic_evals_dataset requires pydantic-evals. "
        "Install with: pip install tracewright[pydantic-evals]"
    ) from e

from tracewright._models import TraceRow
from tracewright._parse import filter_replayable, parse_jsonl
from tracewright._pydantic_ai import parse_pydantic_ai_jsonl


def to_pydantic_evals_dataset(
    source: str | Path | Iterable[TraceRow],
    *,
    name: str | None = None,
    case_name_template: str = "trace-{ts}",
    evaluators: tuple[Evaluator, ...] = (),
    pydantic_ai_logfire: bool = False,
) -> Dataset[str, str, TraceRow]:
    """Build a pydantic_evals.Dataset from a JSONL trace.

    ``source`` accepts an f3dx-shaped JSONL path or an iterable of ``TraceRow``
    records. The legacy ``pydantic_ai_logfire`` flag reads an explicitly
    serialized span-per-line OTel file; it does not read the Logfire Query API
    response envelope. Prefer ``PydanticAITraceExporter.rows`` for new code.

    `evaluators` forwards to pydantic_evals.Dataset; pass any of its built-in
    evaluators (Equals, IsInstance, Contains, Python, MaxDuration, LLMJudge)
    or custom Evaluator subclasses for embedding-cosine, semantic similarity,
    schema validation, etc.

    Each yielded Case has:
        inputs           = TraceRow.prompt
        expected_output  = TraceRow.output
        metadata         = the full TraceRow (system_prompt, model, tokens, etc.)
        name             = case_name_template.format(...) using TraceRow attrs
    """
    rows: Iterable[TraceRow]
    if isinstance(source, str | Path):
        if pydantic_ai_logfire:
            rows = parse_pydantic_ai_jsonl(source)
        else:
            rows = filter_replayable(parse_jsonl(source))
    else:
        rows = source

    cases: list[Case[str, str, TraceRow]] = []
    for i, row in enumerate(rows):
        if row.prompt is None or row.output is None:
            continue
        case_name = case_name_template.format(
            ts=row.ts,
            i=i,
            model=row.model or "unknown",
        )
        cases.append(
            Case[str, str, TraceRow](
                name=case_name,
                inputs=row.prompt,
                expected_output=row.output,
                metadata=row,
            )
        )
    if name is None:
        name = Path(source).stem if isinstance(source, str | Path) else "tracewright-eval"
    return Dataset[str, str, TraceRow](name=name, cases=cases, evaluators=evaluators)
