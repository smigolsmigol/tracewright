"""Pydantic Canary case for Tracewright's normalized trace rows."""

from tracewright import TraceRow


def run(value):
    return TraceRow.model_validate(value).model_dump(mode="json")
