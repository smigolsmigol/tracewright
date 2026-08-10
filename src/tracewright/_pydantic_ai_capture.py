"""Supported in-process capture for Pydantic AI OpenTelemetry spans."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock

try:
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
except ImportError as e:
    raise ImportError(
        "PydanticAITraceExporter requires the pydantic-ai extra. Install with: pip install tracewright[pydantic-ai]"
    ) from e

from tracewright._models import TraceRow
from tracewright._pydantic_ai import GEN_AI_INPUT, GEN_AI_OUTPUT, trace_row_from_pydantic_ai_attributes


@dataclass(frozen=True)
class CaptureStats:
    """Disposition counts for one exporter instance."""

    spans_seen: int
    rows_captured: int
    non_model_spans: int
    unreplayable_model_spans: int


class PydanticAITraceExporter(SpanExporter):
    """Collect replayable Pydantic AI model-request spans in memory.

    Add this exporter to an OpenTelemetry ``SimpleSpanProcessor`` or
    ``BatchSpanProcessor``, then pass the provider through Pydantic AI's
    ``InstrumentationSettings``. Non-model spans are ignored. Model spans
    whose prompt or output content is missing, redacted, or malformed are
    counted but never promoted into replay cases.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._rows: list[TraceRow] = []
        self._spans_seen = 0
        self._non_model_spans = 0
        self._unreplayable_model_spans = 0

    @property
    def rows(self) -> tuple[TraceRow, ...]:
        """Return an immutable snapshot of captured rows."""
        with self._lock:
            return tuple(self._rows)

    @property
    def stats(self) -> CaptureStats:
        """Return a consistent snapshot of capture dispositions."""
        with self._lock:
            return CaptureStats(
                spans_seen=self._spans_seen,
                rows_captured=len(self._rows),
                non_model_spans=self._non_model_spans,
                unreplayable_model_spans=self._unreplayable_model_spans,
            )

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        captured: list[TraceRow] = []
        non_model = 0
        unreplayable = 0

        for span in spans:
            attrs = dict(span.attributes or {})
            is_model_span = GEN_AI_INPUT in attrs or GEN_AI_OUTPUT in attrs
            if not is_model_span:
                non_model += 1
                continue

            context = span.context
            row = trace_row_from_pydantic_ai_attributes(
                attrs,
                ts=float(span.start_time or 0) / 1e9,
                duration_ms=_duration_ms(span),
                source="pydantic-ai-otel-v5",
                trace_id=f"{context.trace_id:032x}" if context is not None else None,
                span_id=f"{context.span_id:016x}" if context is not None else None,
            )
            if row is None:
                unreplayable += 1
            else:
                captured.append(row)

        with self._lock:
            self._spans_seen += len(spans)
            self._non_model_spans += non_model
            self._unreplayable_model_spans += unreplayable
            self._rows.extend(captured)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        """No resources are held beyond in-memory rows."""

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        """Rows are recorded synchronously, so there is nothing to flush."""
        del timeout_millis
        return True


def _duration_ms(span: ReadableSpan) -> float:
    if span.start_time is None or span.end_time is None:
        return 0.0
    return float(span.end_time - span.start_time) / 1e6
