"""Shared example schema for the per-domain example packages below — the
`ai_tutor.examples` counterpart of `ai_tutor.tools.common`. Kept in its own
module (not `bank.py`) so a domain's `examples.py` can import just the type
without importing the aggregator, same reasoning as tools importing from
`ai_tutor.tool_names` rather than `ai_tutor.tools.__init__`.
"""

from pydantic import BaseModel

from ai_tutor.modules.hint import HintOutput
from ai_tutor.modules.solution import SolutionOutput


class ExampleSpec(BaseModel):
    key: str
    question: str
    hint_output: HintOutput | None = None
    solution_output: SolutionOutput | None = None
