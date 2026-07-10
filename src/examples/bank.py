"""Aggregates the few-shot example bank from its per-domain packages below
(`math/`, `physics/`, `text/`, `measurement/`, `quant/`, `datetime/`,
`chemistry/`) — the `examples` counterpart of `tools`
aggregating `RAW_TOOLS_BY_DOMAIN` from its domain packages. Each domain
package has an `examples.py` with that domain's `EXAMPLES: list[ExampleSpec]`
(authored/reviewed in code like `tools.TOOL_EXEMPLARS`, not
captured at runtime) — some domains start with an empty list until curated.

`examples.catalog.sync_examples` (`just sync-examples`) embeds each
example's `question` and upserts it into `storages.postgres.FewShotExample`,
one row per `key` (globally unique across all domains, not just within one).
Growing the bank is adding an entry to the relevant domain's `examples.py`
and re-running the sync — no schema/code change needed elsewhere. Add a new
domain by mirroring an existing one: a package with `examples.py` +
`__init__.py`, then list it in `_EXAMPLE_DOMAINS` below.
"""

from examples import chemistry as chemistry_domain
from examples import datetime as datetime_domain
from examples import math as math_domain
from examples import measurement as measurement_domain
from examples import physics as physics_domain
from examples import quant as quant_domain
from examples import text as text_domain
from examples.common import ExampleSpec
from tool_names import ToolDomain

# Mirrors tools._CATALOG_DOMAINS: the single place pairing a
# ToolDomain to the package whose EXAMPLES it scopes.
_EXAMPLE_DOMAINS: dict[ToolDomain, object] = {
    ToolDomain.MATH: math_domain,
    ToolDomain.TEXT: text_domain,
    ToolDomain.MEASUREMENT: measurement_domain,
    ToolDomain.QUANT: quant_domain,
    ToolDomain.DATETIME: datetime_domain,
    ToolDomain.PHYSICS: physics_domain,
    ToolDomain.CHEMISTRY: chemistry_domain,
}

EXAMPLES_BY_DOMAIN: dict[ToolDomain, list[ExampleSpec]] = {
    domain: list(pkg.EXAMPLES) for domain, pkg in _EXAMPLE_DOMAINS.items()
}

# Flat list every domain's examples feed into — the shape
# examples.catalog.sync_examples/examples.retriever
# consume; retrieval itself is domain-agnostic (ranked purely by question
# similarity, scoped only by ExampleOutputField), so domain grouping is a
# code-organization concern, not a storage/retrieval one.
EXAMPLES: list[ExampleSpec] = [
    example for examples in EXAMPLES_BY_DOMAIN.values() for example in examples
]

__all__ = ["EXAMPLES", "EXAMPLES_BY_DOMAIN", "ExampleSpec"]
