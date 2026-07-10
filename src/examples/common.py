"""Shared example schema for the per-domain example packages below — the
`examples` counterpart of `tools.common`. Kept in its own
module (not `bank.py`) so a domain's `examples.py` can import just the type
without importing the aggregator, same reasoning as tools importing from
`tool_names` rather than `tools.__init__`.
"""

from pydantic import BaseModel

from modules.hint import HintOutput
from modules.solution import SolutionOutput
from tool_names import ToolDomain


class ExampleSpec(BaseModel):
    key: str
    question: str
    # `domain` is stamped by `examples.loader.load_examples` from the
    # directory an example's YAML file lives under — never authored in the
    # file itself, same "directory is the domain" convention `tools` uses.
    # `grade`/`school` are plain optional metadata authored directly in a
    # given example's YAML (no fixed vocabulary defined yet, so no enum —
    # add one once a concrete set of values exists). All three are retrieval
    # filters `ExampleRetriever.retrieve` can narrow on, mirroring the tool
    # router's domain-scoped ranking.
    domain: ToolDomain | None = None
    grade: str | None = None
    school: str | None = None
    hint_output: HintOutput | None = None
    solution_output: SolutionOutput | None = None
