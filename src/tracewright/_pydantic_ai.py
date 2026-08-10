"""Normalize explicitly serialized Pydantic AI OpenTelemetry spans.

This parser expects one span object per JSONL line. It is not a parser for the
Logfire Query API response envelope or for OTLP protobuf payloads. Use
``PydanticAITraceExporter`` for the supported in-process capture path.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from tracewright._models import TraceRow

GEN_AI_INPUT = "gen_ai.input.messages"
GEN_AI_OUTPUT = "gen_ai.output.messages"
GEN_AI_MODEL = "gen_ai.request.model"
GEN_AI_SYSTEM_INSTRUCTIONS = "gen_ai.system_instructions"
GEN_AI_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"


def parse_pydantic_ai_jsonl(source: str | Path | Iterable[str]) -> Iterator[TraceRow]:
    """Parse explicit Pydantic AI OTel span JSONL into ``TraceRow`` records.

    Skips spans that aren't model-request spans (no gen_ai.input/output
    attributes). Each yielded TraceRow has prompt + system_prompt + output +
    model populated, ready to feed into ReplayEngine.
    """
    if isinstance(source, str | Path):
        with open(source, encoding="utf-8") as f:
            yield from _parse_lines(f)
    else:
        yield from _parse_lines(source)


def _parse_lines(lines: Iterable[str]) -> Iterator[TraceRow]:
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        try:
            span = json.loads(line)
        except json.JSONDecodeError:
            continue
        row = _span_to_trace_row(span)
        if row is not None:
            yield row


def _span_to_trace_row(span: dict[str, Any]) -> TraceRow | None:
    """Map a single OTel span dict to a TraceRow, or None if not replayable."""
    raw_attrs: Any = span.get("attributes") or {}
    attrs: dict[str, Any]
    if isinstance(raw_attrs, list):
        # Some OTel exporters emit attributes as [{key, value}, ...]; flatten.
        attrs = {item.get("key"): _otel_value(item.get("value")) for item in raw_attrs}
    else:
        attrs = raw_attrs

    return trace_row_from_pydantic_ai_attributes(
        attrs,
        ts=span.get("start_time_unix_nano", 0) / 1e9 if "start_time_unix_nano" in span else 0.0,
        duration_ms=_duration_ms(span),
        source="pydantic-ai-otel-jsonl",
        trace_id=_optional_str(span.get("trace_id")),
        span_id=_optional_str(span.get("span_id")),
    )


def trace_row_from_pydantic_ai_attributes(
    attrs: dict[str, Any],
    *,
    ts: float,
    duration_ms: float,
    source: str,
    trace_id: str | None = None,
    span_id: str | None = None,
) -> TraceRow | None:
    """Map current Pydantic AI GenAI attributes to a replayable row.

    Returns ``None`` for non-model spans, malformed payloads, and telemetry
    whose content was intentionally redacted.
    """
    raw_input = attrs.get(GEN_AI_INPUT)
    raw_output = attrs.get(GEN_AI_OUTPUT)
    if not raw_input or not raw_output:
        return None

    try:
        input_messages = json.loads(raw_input) if isinstance(raw_input, str) else raw_input
        output_messages = json.loads(raw_output) if isinstance(raw_output, str) else raw_output
    except json.JSONDecodeError:
        return None

    if not _is_message_list(input_messages) or not _is_message_list(output_messages):
        return None

    prompt, system_prompt = _flatten_input(input_messages)
    explicit_instructions = _flatten_system_instructions(attrs.get(GEN_AI_SYSTEM_INSTRUCTIONS))
    if explicit_instructions:
        system_prompt = explicit_instructions
    output = _flatten_output(output_messages)
    if prompt is None or output is None:
        return None

    return TraceRow(
        ts=ts,
        duration_ms=duration_ms,
        iterations=1,
        tool_calls_executed=0,
        messages_count=len(input_messages) + len(output_messages),
        prompt=prompt,
        system_prompt=system_prompt,
        output=output,
        model=_optional_str(attrs.get(GEN_AI_MODEL)),
        input_tokens=_nonnegative_int(attrs.get(GEN_AI_INPUT_TOKENS)),
        output_tokens=_nonnegative_int(attrs.get(GEN_AI_OUTPUT_TOKENS)),
        source=source,
        trace_id=trace_id,
        span_id=span_id,
    )


def _is_message_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, dict) for item in value)


def _flatten_system_instructions(raw: Any) -> str | None:
    if raw is None:
        return None
    try:
        parts = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return None
    if not isinstance(parts, list):
        return None
    chunks = [part.get("content") for part in parts if isinstance(part, dict) and part.get("type") == "text"]
    text = "\n".join(chunk for chunk in chunks if isinstance(chunk, str) and chunk)
    return text or None


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _nonnegative_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int | float) and value >= 0:
        return int(value)
    return 0


def _otel_value(v: Any) -> Any:
    """OTel attribute values come in tagged-union form: {'stringValue': 's'}."""
    if isinstance(v, dict):
        for key in ("stringValue", "intValue", "doubleValue", "boolValue"):
            if key in v:
                return v[key]
    return v


def _duration_ms(span: dict[str, Any]) -> float:
    end = span.get("end_time_unix_nano")
    start = span.get("start_time_unix_nano")
    if not isinstance(end, int | float) or not isinstance(start, int | float):
        return 0.0
    return float(end - start) / 1e6


def _flatten_input(messages: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    """Pull the user prompt + system prompt out of pydantic-ai's ChatMessage list.

    pydantic-ai emits one ChatMessage per role with a parts list; user and
    system parts are TextPart {type: 'text', content: '...'}. We flatten into
    a single prompt string (last user message) + system_prompt (concatenated
    system parts).
    """
    prompt: str | None = None
    system_parts: list[str] = []
    for msg in messages:
        role = msg.get("role")
        text = _join_text_parts(msg.get("parts") or [])
        if role == "system" and text:
            system_parts.append(text)
        elif role == "user" and text:
            prompt = text
    return prompt, "\n".join(system_parts) if system_parts else None


def _flatten_output(messages: list[dict[str, Any]]) -> str | None:
    """Output is a single OutputMessage with role=assistant; concat its parts."""
    for msg in messages:
        if msg.get("role") == "assistant":
            text = _join_text_parts(msg.get("parts") or [])
            if text:
                return text
    return None


def _join_text_parts(parts: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for part in parts:
        content = part.get("content")
        if part.get("type") == "text" and isinstance(content, str):
            chunks.append(content)
    return "".join(chunks)
