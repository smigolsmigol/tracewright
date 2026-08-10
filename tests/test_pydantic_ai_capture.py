"""Real-runtime tests for the supported Pydantic AI capture path."""

from __future__ import annotations

from pathlib import Path

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from pydantic_ai import Agent, InstrumentationSettings
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.models.test import TestModel
from pydantic_evals import Dataset

from tracewright import PydanticAITraceExporter, TraceRow, to_pydantic_evals_dataset


def _instrumented_agent(
    exporter: PydanticAITraceExporter,
    *,
    include_content: bool = True,
) -> Agent[None, str]:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    settings = InstrumentationSettings(tracer_provider=provider, include_content=include_content)
    return Agent(
        TestModel(),
        instructions="Answer concisely.",
        capabilities=[Instrumentation(settings=settings)],
    )


def test_current_pydantic_ai_spans_become_evaluation_cases(tmp_path: Path) -> None:
    exporter = PydanticAITraceExporter()
    agent = _instrumented_agent(exporter)

    result = agent.run_sync("What is 2+2?")

    assert len(exporter.rows) == 1
    row = exporter.rows[0]
    assert row.prompt == "What is 2+2?"
    assert row.system_prompt == "Answer concisely."
    assert row.output == result.output
    assert row.model == "test"
    assert row.input_tokens > 0
    assert row.output_tokens > 0
    assert row.source == "pydantic-ai-otel-v5"
    assert row.trace_id is not None and len(row.trace_id) == 32
    assert row.span_id is not None and len(row.span_id) == 16

    dataset = to_pydantic_evals_dataset(exporter.rows, name="runtime-proof")
    report = dataset.evaluate_sync(lambda _: result.output)
    assert len(report.cases) == 1

    path = tmp_path / "runtime-proof.yaml"
    dataset.to_file(path)
    restored = Dataset[str, str, TraceRow].from_file(path)
    restored_row = restored.cases[0].metadata
    assert restored_row.prompt == row.prompt
    assert restored_row.output == row.output
    assert restored_row.model == row.model
    assert restored_row.duration_ms == row.duration_ms
    assert restored_row.source == row.source
    assert restored_row.trace_id == row.trace_id
    assert restored_row.span_id == row.span_id

    assert exporter.stats.rows_captured == 1
    assert exporter.stats.non_model_spans > 0


def test_redacted_model_span_is_counted_but_not_promoted() -> None:
    exporter = PydanticAITraceExporter()
    _instrumented_agent(exporter, include_content=False).run_sync("private prompt")

    assert exporter.rows == ()
    assert exporter.stats.unreplayable_model_spans == 1


def test_malformed_model_span_fails_closed() -> None:
    class FakeSpan:
        def __init__(self) -> None:
            self.attributes = {
                "gen_ai.input.messages": "not-json",
                "gen_ai.output.messages": "[]",
            }
            self.start_time = 1
            self.end_time = 2
            self.context = None

    exporter = PydanticAITraceExporter()
    result = exporter.export([FakeSpan()])  # type: ignore[list-item]

    assert result is SpanExportResult.SUCCESS
    assert exporter.rows == ()
    assert exporter.stats.unreplayable_model_spans == 1
    assert exporter.force_flush()
    assert exporter.shutdown() is None
