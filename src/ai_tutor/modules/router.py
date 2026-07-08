"""Layer-1b intent-confirmation module for the 2-layer tool router.

`ai_tutor.tools.router.ToolRouter` narrows a query to a handful of candidate
`ToolDomain`s by embedding search (Layer 1a, over `storages.postgres.
AiToolDomain`) before calling this module to confirm — or reject — one of
those candidates, rather than classifying from the full taxonomy of every
domain a task is allowed to use. Given a user request and that narrowed
candidate list, it returns the single domain the request most likely needs —
or `None` when no candidate clearly applies. A normal `BaseModule` (its
reply is schema-validated by the gateway, not free text), so it gets gateway
fallback/circuit-breaking like every other LLM call; routed through
`TaskType.ROUTER` (LIGHT tier) by its caller.

Reasoning-before-verdict (same idiom as `JudgeModule`) so the domain choice is
conditioned on a brief rationale rather than guessed; `domain_id` is a bare
string (not an enum) because the *candidate* set varies per call — the
caller validates the returned id against the candidates it offered and
treats anything unrecognized, or `None`, as "domain not found"."""

from pydantic import BaseModel, Field

from ai_tutor.modules.base import BaseModule, ModuleConfig

DEFAULT_ROUTER_PROMPT = """\
You are a fast intent router for a tutoring system's tools. You are given a
student's message and a short list of candidate tool DOMAINS (already
narrowed by semantic search), each with an id and a short description of the
domain it covers. Pick the SINGLE domain whose tools are most likely needed
to answer the message, return its id, and rate your confidence.

Choose a domain whenever the message plausibly involves that domain's kind of
work (a calculation, conversion, lookup, etc.). Return null when the message
is purely conceptual/discussion with no chance of needing any listed domain's
tools, or when none of the candidates actually fit.

`confidence` (0-1) is how sure you are that the chosen domain's routine tools
can ACTUALLY handle the request on their own. Give HIGH confidence for a
direct, in-domain task (evaluate an expression, convert units, compute a
mean). Give LOW confidence when the problem is hard, unusual, or multi-step
in a way a single domain's basic tools won't cleanly cover — a proof, a
closed-form derivation, a combinatorial recurrence, a request for a named
advanced method (matrix exponentiation, generating functions, induction,
...), or a question spanning several domains — even if one candidate looks
superficially closest, and even if part of the request (like one intermediate
numeric value) could be ground out with the domain's basic tools. A low
score means no tool domain is a good fit for this request (an escalation path
built for exactly those hard cases is always available separately), so err
low when unsure rather than forcing a routine tool onto a problem it can't
solve.

Reason briefly first, then give the id (or null) and the confidence."""


class ToolDomainChoice(BaseModel):
    """One selectable domain in the router's taxonomy."""

    domain_id: str
    description: str


class RouterInput(BaseModel):
    query: str
    domains: list[ToolDomainChoice]


class RouterOutput(BaseModel):
    # Reasoning first so the id is conditioned on it, not the other way round.
    reasoning: str
    domain_id: str | None = Field(
        default=None, description="The chosen domain's id, or null if none clearly applies."
    )
    # Defaults to fully-confident so a model/schema that omits it (or a test
    # constructing the output by hand) behaves as a normal confident route;
    # the router only *falls back* on an explicit low score.
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="0-1 confidence that the chosen domain's routine tools can handle the "
        "request; low for hard/unusual/multi-domain problems.",
    )


class RouterModule(BaseModule[RouterInput, RouterOutput]):
    output_schema = RouterOutput

    def render_input(self, data: RouterInput) -> str:
        lines = [f"- {choice.domain_id}: {choice.description}" for choice in data.domains]
        taxonomy = "\n".join(lines)
        return f"Tool domains:\n{taxonomy}\n\nStudent message:\n{data.query}"


def default_router_config(model_chain: list[str] | None) -> ModuleConfig:
    return ModuleConfig(
        model_chain=model_chain, system_prompt=DEFAULT_ROUTER_PROMPT, temperature=0.0
    )
