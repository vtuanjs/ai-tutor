"""Tools layer: external capabilities the model can request during a call.

Each domain lives in its own package below (`math/`, `text/`,
`measurement/`, `quant/`, `datetime/`, `physics/`, `chemistry/`), each with:
- `tools.py` — the raw `@tool`s, typed schema + selection-prompt docstring,
  and the domain's `RAW_TOOLS` list (the single source of that ordering)
- `__init__.py` — exposes `RAW_TOOLS`, the thing this module assembles the
  registry and the Layer-2 catalog from

`escalation/` is the one domain that still has a "domain tool" in the old
sense: it has no `tools.py`/raw tools of its own — its `agent.py` wraps a
stronger-model, thinking-mode fallback behind `escalation_tools_agent`
(built with `domain_agent.make_domain_tool`), the catch-all the orchestrator
delegates to when no domain's tools cover a computational question. Every
other domain's tools are selected and bound directly by the 2-layer router
(`ai_tutor.tools.router.ToolRouter`) — there is no per-domain sub-agent
anymore (see `domain_agent.py`'s docstring for why that was removed).

`TOOL_REGISTRY` holds every raw tool plus `escalation_tools_agent` by name.
There is no per-task domain allowlist: `ai_tutor.tools.router.ToolRouter`
always routes across every domain in `RAW_TOOLS_BY_DOMAIN`, picking the
relevant one per query via embedding search + LLM confirmation.
`ai_tutor.settings.TutorSettings.task_tools` is a narrow escape hatch, not
a grant list — an explicit raw tool-name override that bypasses routing
entirely when non-empty (see `ai_tutor.tools.router`'s module docstring).

The model only *requests* a call; execution happens in TutorFlow's bounded
tool loop, and this registry is the whitelist — a hallucinated tool name
resolves to nothing.
"""

from langchain_core.tools import BaseTool

from ai_tutor.tool_names import ToolDomain
from ai_tutor.tools import chemistry as chemistry_domain
from ai_tutor.tools import datetime as datetime_domain
from ai_tutor.tools import escalation as escalation_domain
from ai_tutor.tools import math as math_domain
from ai_tutor.tools import measurement as measurement_domain
from ai_tutor.tools import physics as physics_domain
from ai_tutor.tools import quant as quant_domain
from ai_tutor.tools import text as text_domain

# The domains that own raw tools, keyed by their catalog `domain_id` — the
# single source pairing a `ToolDomain` to the package whose `RAW_TOOLS` it
# scopes. Both the raw-tool registry and the Layer-2 catalog (`AiTool.
# domain_id`, populated by `ai_tutor.tools.catalog.sync_tool_catalog`) are
# derived from this, so a new domain is added in exactly one place.
_CATALOG_DOMAINS: dict[ToolDomain, object] = {
    ToolDomain.MATH: math_domain,
    ToolDomain.TEXT: text_domain,
    ToolDomain.MEASUREMENT: measurement_domain,
    ToolDomain.QUANT: quant_domain,
    ToolDomain.DATETIME: datetime_domain,
    ToolDomain.PHYSICS: physics_domain,
    ToolDomain.CHEMISTRY: chemistry_domain,
}

# `escalation_tools_agent` is the only remaining real "domain tool" — a
# bindable `BaseTool`, unconditionally bound by `ToolRouter` on every call.
DOMAIN_TOOLS: list[BaseTool] = [escalation_domain.DOMAIN_TOOL]

# Raw tools grouped by their catalog domain id, and the reverse lookup — both
# consumed by `ai_tutor.tools.catalog` (to tag each catalog row with its
# `domain_id`) and by the Layer-2 retriever (to resolve retrieved names back
# to the catalog domain they belong to).
RAW_TOOLS_BY_DOMAIN: dict[ToolDomain, list[BaseTool]] = {
    domain: list(pkg.RAW_TOOLS) for domain, pkg in _CATALOG_DOMAINS.items()
}

TOOL_DOMAIN_OF: dict[str, ToolDomain] = {
    tool.name: domain for domain, tools in RAW_TOOLS_BY_DOMAIN.items() for tool in tools
}

# One-line, router-facing summary of each domain's domain — the Layer-1
# taxonomy. Deliberately terser than the domain tools' own selection-prompt
# descriptions (which the master LLM sees): the router only needs to pick a
# domain, not decide exactly which tool to call.
TOOL_DOMAIN_DESCRIPTIONS: dict[ToolDomain, str] = {
    ToolDomain.MATH: "arithmetic, evaluating expressions, solving equations, and number theory "
    "(primes, factors, gcd/lcm, factorial, Fibonacci)",
    ToolDomain.TEXT: "string manipulation and base64/URL encoding/decoding",
    ToolDomain.MEASUREMENT: "unit conversion (length, weight, speed, temperature, ...) and geometry",
    ToolDomain.QUANT: "descriptive statistics and finance calculations",
    ToolDomain.DATETIME: "calendar/date arithmetic and the current time",
    ToolDomain.PHYSICS: "physics: kinematics, energy, momentum, work/power, waves, circuits, "
    "electrostatics",
    ToolDomain.CHEMISTRY: "chemistry: molarity, moles, ideal gas law, pH, dilutions, percent yield",
}

# Concrete example queries per domain — the Layer-1a retrieval index. A short/
# low-signal query ("2313 x 3333 = ?") matches these example *queries* far
# more strongly than it matches an abstract description, which is where
# description-only embedding routing failed (chemistry outranking math on a
# pure multiplication). `sync_tool_catalog` embeds each of these (plus the
# domain's `TOOL_DOMAIN_DESCRIPTIONS` text as an implicit exemplar) into
# `ai_tool_domain_exemplars`; retrieval ranks a domain by the MAX similarity
# across them. Keep them phrased the way a student actually asks, and cover
# the domain's breadth — this set is small and does not grow with tool count.
DOMAIN_EXEMPLARS: dict[ToolDomain, list[str]] = {
    ToolDomain.MATH: [
        "2313 x 3333 = ?",
        "what is 2313 times 3333",
        "compute 987654 / 321",
        "solve x^2 - 4 = 0",
        "is 97 a prime number",
        "what is the gcd of 48 and 60",
        "5 factorial",
        "12 + 7 * 3",
    ],
    ToolDomain.TEXT: [
        "reverse the string 'hello world'",
        "encode this text in base64",
        "how many characters are in this sentence",
        "url-encode https://example.com/a b",
        "convert this to uppercase",
    ],
    ToolDomain.MEASUREMENT: [
        "convert 10 km to miles",
        "how many pounds is 5 kg",
        "what is 100 fahrenheit in celsius",
        "area of a circle with radius 3",
        "volume of a sphere of radius 2",
    ],
    ToolDomain.QUANT: [
        "what is the average of 3, 5, 8, 12",
        "standard deviation of these numbers",
        "compound interest on $1000 at 5% for 3 years",
        "compute the median of this dataset",
    ],
    ToolDomain.DATETIME: [
        "how many days until christmas",
        "what day of the week was 1 Jan 2000",
        "what is the current time",
        "add 90 days to 2024-03-15",
    ],
    ToolDomain.PHYSICS: [
        "a car accelerates from 0 to 60 mph in 5 seconds, what is its acceleration",
        "kinetic energy of a 2 kg object moving at 10 m/s",
        "how much work is done lifting 5 kg by 2 meters",
        "wavelength of a 440 Hz wave",
    ],
    ToolDomain.CHEMISTRY: [
        "molarity of 2 moles in 4 liters",
        "what is the pH of a 0.01 M HCl solution",
        "how many moles in 18 grams of water",
        "ideal gas law: pressure of 1 mole at 300 K in 5 L",
    ],
}

# Per-tool example queries — the Layer-2 retrieval index, analogous to
# `DOMAIN_EXEMPLARS` but scoping *which tool within a domain*. A partial map:
# a tool absent here is still retrievable via its discovery text (name +
# description), embedded as an implicit exemplar by `sync_tool_catalog`, so
# an unenriched or newly added tool degrades to description-only matching
# rather than becoming invisible. Enrich a tool here (or, at scale, generate
# these) when two tools in one domain are easily confused.
TOOL_EXEMPLARS: dict[str, list[str]] = {
    "calculate": ["2313 x 3333 = ?", "what is 12 + 7 * 3", "compute 987654 / 321"],
    "solve_equation": ["solve x^2 - 4 = 0", "find x where 2x + 3 = 11"],
    "is_prime": ["is 97 a prime number", "is 89 prime"],
    "prime_factors": ["prime factorization of 360", "factor 84 into primes"],
    "gcd_lcm": ["gcd of 48 and 60", "least common multiple of 4 and 6"],
    "factorial": ["5 factorial", "what is 10!"],
    "fibonacci": ["the 10th fibonacci number", "fibonacci sequence up to 100"],
    "is_perfect_square": ["is 144 a perfect square", "is 50 a perfect square"],
}

_RAW_TOOLS: list[BaseTool] = [tool for tools in RAW_TOOLS_BY_DOMAIN.values() for tool in tools]

TOOL_REGISTRY: dict[str, BaseTool] = {tool.name: tool for tool in (*_RAW_TOOLS, *DOMAIN_TOOLS)}


def resolve_tools(names: list[str] | None) -> list[BaseTool]:
    """Map configured tool names to tools, ignoring unknown names."""
    if not names:
        return []
    return [TOOL_REGISTRY[name] for name in names if name in TOOL_REGISTRY]


__all__ = [
    "DOMAIN_EXEMPLARS",
    "DOMAIN_TOOLS",
    "RAW_TOOLS_BY_DOMAIN",
    "TOOL_EXEMPLARS",
    "TOOL_DOMAIN_DESCRIPTIONS",
    "TOOL_DOMAIN_OF",
    "TOOL_REGISTRY",
    "resolve_tools",
]
