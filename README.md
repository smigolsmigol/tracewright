# tracewright

[![CI](https://github.com/smigolsmigol/tracewright/actions/workflows/ci.yml/badge.svg)](https://github.com/smigolsmigol/tracewright/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/tracewright)](https://pypi.org/project/tracewright/)
[![Python](https://img.shields.io/pypi/pyversions/tracewright)](https://pypi.org/project/tracewright/)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/smigolsmigol/tracewright/badge)](https://scorecard.dev/viewer/?uri=github.com/smigolsmigol/tracewright)

Turn captured Pydantic AI OpenTelemetry spans into local, versionable
[`pydantic-evals`](https://ai.pydantic.dev/evals/) datasets.

Tracewright is the bridge between an agent run you observed and an eval case you can replay. It captures the current
Pydantic AI `gen_ai.*` span shape in process, preserves trace identity and usage metadata, and rejects spans whose
prompt or output content is missing, redacted, or malformed.

```text
Pydantic AI run -> OpenTelemetry model span -> TraceRow -> Pydantic Evals Dataset
```

## Quick proof

The example below uses Pydantic AI's `TestModel`, so it runs without an API key or hosted observability service.

```bash
pip install "tracewright[pydantic-ai,pydantic-evals]"
```

```python
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from pydantic_ai import Agent, InstrumentationSettings
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.models.test import TestModel
from pydantic_evals.evaluators import EqualsExpected

from tracewright import PydanticAITraceExporter, to_pydantic_evals_dataset

exporter = PydanticAITraceExporter()
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(exporter))

agent = Agent(
    TestModel(),
    instructions="Answer concisely.",
    capabilities=[Instrumentation(settings=InstrumentationSettings(tracer_provider=provider))],
)
baseline = agent.run_sync("What is 2+2?").output

dataset = to_pydantic_evals_dataset(
    exporter.rows,
    name="agent-regression",
    evaluators=(EqualsExpected(),),
)
report = dataset.evaluate_sync(lambda _: baseline)
print(f"evaluated_cases={len(report.cases)}")
print(exporter.stats)
```

`exporter.rows` is an immutable snapshot. `exporter.stats` distinguishes captured cases, non-model spans, and model
spans that were observed but could not be replayed. Trace and span IDs, timestamps, model name, system instructions,
and token counts survive in each case's metadata.

The complete runnable version is in
[`examples/pydantic_ai_to_evals.py`](examples/pydantic_ai_to_evals.py).

## Why this exists

[Pydantic Evals](https://ai.pydantic.dev/evals/) already owns typed datasets, evaluators, execution, and reports.
[Logfire](https://logfire.pydantic.dev/docs/evaluate/datasets-and-experiments/) adds hosted datasets and manual creation
of cases from production traces. Tracewright does not replace either one.

It covers a narrower workflow: deterministic, local conversion from telemetry you captured into a dataset you can
review, store with the code that consumes it, and replay without depending on a hosted trace-selection step.

## Input boundaries

| Input | Status | Contract |
| --- | --- | --- |
| In-process Pydantic AI OTel spans | Canonical | Current Pydantic AI v5 `gen_ai.*` model-request attributes |
| Enriched f3dx JSONL | Supported | Rows include `prompt`, optional `system_prompt`, and `output` |
| Serialized Pydantic AI span JSONL | Legacy | Exactly one OTel span object per line |
| Logfire Query API response | Not supported | SQL result envelopes are not span-per-line JSONL |
| OTLP HTTP payloads | Not supported | OTLP protobuf is a transport format, not the local dataset boundary |

Content capture is an explicit privacy decision. Pydantic AI instrumentation with `include_content=False` produces
useful telemetry, but not replayable cases; Tracewright counts and refuses those spans. It also does not yet reconstruct
tool calls or full multi-turn agent state. Those are promotion gates, not silent fallbacks.

## Existing JSONL and CLI path

For an enriched f3dx trace:

```python
from tracewright import to_pydantic_evals_dataset

dataset = to_pydantic_evals_dataset("traces.jsonl", name="prod-regression")
dataset.to_file("evals/prod-regression.yaml")
```

The lightweight replay engine and self-contained HTML report remain available for users who do not want the
`pydantic-evals` dependency:

```bash
tracewright replay traces.jsonl \
  --candidate myapp.replay:my_candidate \
  --candidate-model candidate-v2 \
  --report html=report.html \
  --budget "pass_rate=>=1.0,latency_p95=+10%"
```

The command exits `1` on case failures and `2` on budget violations. Supported budget metrics are `latency_p50`,
`latency_p95`, `latency_mean`, `score`, `pass_rate`, `tokens_in`, `tokens_out`, and `tokens_total`. Token budgets are
currently absolute limits over captured baseline usage; relative candidate token comparison is not implemented.

## Development

```bash
python -m pip install -e ".[dev,pydantic-evals]"
ruff check src tests examples
mypy src
pytest -q
python examples/pydantic_ai_to_evals.py
```

CI runs on Linux, macOS, and Windows with Python 3.10 and 3.12.

## License

MIT
