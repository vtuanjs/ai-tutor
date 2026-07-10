"""Shared example schema for the per-domain example packages below — the
`examples` counterpart of `tools.common`. Kept in its own
module (not `bank.py`) so a domain's `examples.py` can import just the type
without importing the aggregator, same reasoning as tools importing from
`tool_names` rather than `tools.__init__`.
"""

from pydantic import BaseModel

from modules.hint import HintOutput
from modules.solution import SolutionOutput


class ExampleSpec(BaseModel):
    key: str
    question: str
    hint_output: HintOutput | None = None
    solution_output: SolutionOutput | None = None
