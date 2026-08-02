"""Local AI: a deterministic rule engine, plus an optional open-weight LLM.

The division of labour is the important part. ``rules`` computes every
finding and every number. ``runtime`` loads a local GGUF model. ``advisor``
asks that model to turn the findings into prose, and constrains it so it
cannot invent facts. No paid API, no tokens, no network at inference time.
"""

from retrack.ai.advisor import Advice, advise, explain_step
from retrack.ai.rules import Insight, evaluate, rule_names
from retrack.ai.runtime import LocalLLM, describe_runtime, find_local_models, get_llm

__all__ = [
    "Advice",
    "Insight",
    "LocalLLM",
    "advise",
    "describe_runtime",
    "evaluate",
    "explain_step",
    "find_local_models",
    "get_llm",
    "rule_names",
]
