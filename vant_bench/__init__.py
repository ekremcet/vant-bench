"""vant-bench: a task-scored benchmark toolkit for voice-AI transports.

The package provides the from-scratch benchmark runtime:

``schema``       the trace format of live transport runs, and ``validate_trace_dir``
``adapters``     interfaces for ASR, tool-calling, full-duplex, codec, transport, and judge plugins;
                 CPU mock adapters; OpenAI-compatible HTTP and PyTorch/CTranslate2 adapters
``guard``        the lexical evidence guard for LLM judges (``apply_lexical_evidence_guard``)
``channel``, ``opus_codec``  seeded Gilbert-Elliott loss masks, Mimi/Haru loss models, and libopus 1.6.1 bindings
``steering``     ``SteeringPolicy`` interface and closed-loop trajectory simulator
``interruption`` ``VADAdapter`` interface, streaming endpointing, barge-in cut-off, and flow-pivot scorers
``text``, ``toolcalls``      word error rate, critical tokens, and exact tool calls (standard library only)
``cli``          the ``vant-bench`` command

The live Rust transport harness (``harness/``) and 3-container Docker netem testbed (``testbed/``)
live alongside this package in the repository.
"""

from .guard import JudgeResult, apply_lexical_evidence_guard
from .steering import SteeringController, SteeringPolicy, load_policy

__version__ = "1.0.0"
__all__ = [
    "JudgeResult",
    "SteeringController",
    "SteeringPolicy",
    "apply_lexical_evidence_guard",
    "load_policy",
    "validate_trace_dir",
    "__version__",
]


def validate_trace_dir(path, max_runs=None, arrays=True):
    """Validate a trace archive (see :func:`vant_bench.schema.validate_trace_dir`; this needs numpy)."""
    from .schema import validate_trace_dir as validate

    return validate(path, max_runs=max_runs, arrays=arrays)
