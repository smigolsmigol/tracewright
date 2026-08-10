"""No-key Pydantic AI trace-to-eval proof.

Run with:
    pip install -e ".[pydantic-ai,pydantic-evals]"
    python examples/pydantic_ai_to_evals.py
"""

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
    name="pydantic-ai-runtime-proof",
    evaluators=(EqualsExpected(),),
)
report = dataset.evaluate_sync(lambda _: baseline)
print(f"evaluated_cases={len(report.cases)}")
print(exporter.stats)
