"""Repo-owned Langfuse monitoring: the score configs and dashboard widgets for
this project's deterministic quality signals, defined as versioned code instead
of clicked-in-a-UI state that only exists on one server.

Langfuse stores score configs, widgets, dashboards, and alerts *per project on
the server* — none of it lives in the repo or travels with a deploy. Point the
app at a fresh Langfuse (a new self-hosted instance, staging vs prod) and every
dashboard is gone even though the scores still emit, because emission only needs
the `LANGFUSE_*` env vars (`ai_tutor.langfuse_utils.score_current_trace`). This
module is the source of truth for the monitoring *surface* so
`just langfuse-bootstrap` recreates it on any server in one command — the same
monitoring-as-code principle `docs/ai.md` argues for prompts and evals.

Idempotency differs by resource because the public API does:
  - Score configs have a list endpoint, so they're matched by name and created
    only when absent (never duplicated, never mutated in place — dataType can't
    be changed via the API; archive + recreate is a manual UI step).
  - Widgets are create-only (the unstable public API has no list or delete), so
    created ids are tracked in a local, gitignored state file keyed by server
    URL. That keeps re-runs from piling up duplicates while still creating fresh
    on a server we've never bootstrapped.

Two steps stay manual because the public API doesn't cover them, and the CLI
prints them every run: dropping a widget onto a dashboard grid, and wiring an
alert on the score. The score *names* here are asserted against the emitters in
`tests/test_langfuse_monitoring.py` so a rename can't silently orphan a widget.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Score names — must match the emitters (`ai_tutor.tools.router._emit_router_
# degraded`, `ai_tutor...tutor_flow`, `ai_gateway.tracing.LangfuseCostTracer`).
# Kept as local constants (not imported) so this ops CLI stays decoupled from
# the flow's heavy import chain; a drift guard test asserts they agree.
ROUTER_DEGRADED_SCORE = "router_degraded"
TOOL_COMPLIANCE_SCORE = "tool_compliance"
COST_SCORE = "cost_usd"
PROMPT_VERSION_SCORE = "prompt_version"
# Cause labels, in `RouterDegradedCause` declaration order (the guard test pins
# this to the enum). Their numeric category values are the index — arbitrary,
# since the emitted categorical score carries the label as its value.
ROUTER_DEGRADED_CAUSES = ("domain_catalog_error", "confirm_unavailable", "tool_catalog_error")

_STATE_ENV = "LANGFUSE_MONITORING_STATE"
_DEFAULT_STATE_PATH = ".langfuse-monitoring-state.json"
_HTTP_TIMEOUT_SECONDS = 30.0
_SCORE_CONFIG_PAGE_LIMIT = 100


class ScoreConfigSpec(BaseModel):
    """One Langfuse score config, in this repo's terms. `request_body` renders
    it to the `POST /api/public/score-configs` shape."""

    name: str
    data_type: Literal["NUMERIC", "CATEGORICAL", "BOOLEAN", "TEXT"]
    description: str
    # Category labels for CATEGORICAL configs; numeric value is the index.
    categories: tuple[str, ...] | None = None
    min_value: float | None = None
    max_value: float | None = None

    def request_body(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "name": self.name,
            "dataType": self.data_type,
            "description": self.description,
        }
        if self.categories is not None:
            body["categories"] = [
                {"label": label, "value": i} for i, label in enumerate(self.categories)
            ]
        if self.min_value is not None:
            body["minValue"] = self.min_value
        if self.max_value is not None:
            body["maxValue"] = self.max_value
        return body


class WidgetMetric(BaseModel):
    measure: str
    agg: str


class WidgetFilter(BaseModel):
    column: str
    operator: str
    type: str
    value: Any = None
    key: str | None = None


class WidgetSpec(BaseModel):
    """One reusable dashboard widget. `request_body` renders it to the
    `POST /api/public/unstable/dashboard-widgets` shape (chartConfig.type is
    always forced to match chartType, which the API requires)."""

    name: str
    description: str
    view: Literal["observations", "scores-numeric", "scores-categorical"]
    dimensions: tuple[str, ...]
    metrics: tuple[WidgetMetric, ...]
    filters: tuple[WidgetFilter, ...]
    chart_type: str
    chart_config: dict[str, Any] = Field(default_factory=dict)

    def request_body(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "view": self.view,
            "dimensions": [{"field": f} for f in self.dimensions],
            "metrics": [m.model_dump() for m in self.metrics],
            "filters": [f.model_dump(exclude_none=True) for f in self.filters],
            "chartType": self.chart_type,
            "chartConfig": {"type": self.chart_type, **self.chart_config},
        }


# --- The monitoring surface itself (the reviewable source of truth) ---

SCORE_CONFIGS: tuple[ScoreConfigSpec, ...] = (
    ScoreConfigSpec(
        name=ROUTER_DEGRADED_SCORE,
        data_type="CATEGORICAL",
        categories=ROUTER_DEGRADED_CAUSES,
        description=(
            "Fires only on INFRASTRUCTURE-caused tool-routing degradation to "
            "escalation-only (NOT a correct 'no domain fits' verdict). The "
            "category value is the failing layer: domain_catalog_error (Layer 1a "
            "embedding/DB), confirm_unavailable (Layer 1b confirm model chain "
            "exhausted), tool_catalog_error (Layer 2 embedding/DB). Any nonzero "
            "count is a canary for silent routing collapse."
        ),
    ),
    ScoreConfigSpec(
        name=TOOL_COMPLIANCE_SCORE,
        data_type="NUMERIC",
        min_value=0.0,
        max_value=1.0,
        description=(
            "On a confident compute-domain match: 1.0 = the model called a tool, "
            "0.0 = the escalation fallback had to be forced. Judge-free, "
            "model-cost-free; the mean is how often routing's mandatory-tool "
            "guarantee fired instead of the model complying on its own."
        ),
    ),
    ScoreConfigSpec(
        name=COST_SCORE,
        data_type="NUMERIC",
        min_value=0.0,
        description=(
            "Estimated USD cost of one successful gateway model attempt, from "
            "ai_gateway.pricing's static per-model price table applied to the "
            "provider's usage_metadata (ai_gateway.tracing.LangfuseCostTracer). "
            "The comment on each score carries the model id. Sum over time is "
            "total estimated spend; prices are hand-maintained estimates, not "
            "synced to provider billing."
        ),
    ),
    ScoreConfigSpec(
        name=PROMPT_VERSION_SCORE,
        data_type="CATEGORICAL",
        description=(
            "First 12 hex chars of a SHA-256 of the resolved system prompt text "
            "(pkg.utils.short_hash) actually used by one chat/hint/solution call "
            "(ai_tutor.agents.ai_tutor.flows.tutor_flow). No fixed category list — "
            "the value is a content hash, so it changes whenever the prompt text "
            "does. Lets a live quality regression be pinned to which prompt "
            "edit was active, instead of just a deploy time window."
        ),
    ),
)

WIDGETS: tuple[WidgetSpec, ...] = (
    WidgetSpec(
        name="Router degraded — by cause over time",
        description=(
            "Count of router_degraded scores over time, split by cause. Each "
            "score = one query where tool routing collapsed to escalation-only "
            "from an infrastructure failure. A sustained nonzero bar means that "
            "routing layer is broken; the cause tells you which."
        ),
        view="scores-categorical",
        dimensions=("stringValue",),
        metrics=(WidgetMetric(measure="count", agg="count"),),
        filters=(
            WidgetFilter(column="name", operator="=", value=ROUTER_DEGRADED_SCORE, type="string"),
        ),
        chart_type="BAR_TIME_SERIES",
    ),
    WidgetSpec(
        name="Tool compliance rate over time",
        description=(
            "Mean tool_compliance over time, split by environment. Trends how "
            "often, on a confident compute-domain match, the model called a tool "
            "on its own (1.0) vs the escalation fallback being forced (0.0). A "
            "falling line means model compliance is degrading."
        ),
        view="scores-numeric",
        dimensions=("environment",),
        metrics=(WidgetMetric(measure="value", agg="avg"),),
        filters=(
            WidgetFilter(column="name", operator="=", value=TOOL_COMPLIANCE_SCORE, type="string"),
        ),
        chart_type="LINE_TIME_SERIES",
    ),
    WidgetSpec(
        name="Estimated cost (USD) over time",
        description=(
            "Sum of cost_usd scores over time, split by environment. Each score "
            "is one successful model attempt's estimated cost from ai_gateway's "
            "static pricing table — trends total estimated spend, not synced to "
            "actual provider billing."
        ),
        view="scores-numeric",
        dimensions=("environment",),
        metrics=(WidgetMetric(measure="value", agg="sum"),),
        filters=(WidgetFilter(column="name", operator="=", value=COST_SCORE, type="string"),),
        chart_type="LINE_TIME_SERIES",
    ),
    WidgetSpec(
        name="Prompt versions active — by hash over time",
        description=(
            "Count of prompt_version scores over time, split by hash value. Each "
            "distinct bar is a distinct prompt-text version live in production; "
            "a new bar appearing lines up a regression with the prompt edit that "
            "introduced it."
        ),
        view="scores-categorical",
        dimensions=("stringValue",),
        metrics=(WidgetMetric(measure="count", agg="count"),),
        filters=(
            WidgetFilter(column="name", operator="=", value=PROMPT_VERSION_SCORE, type="string"),
        ),
        chart_type="BAR_TIME_SERIES",
    ),
)


# --- Applying the surface to a server ---


class LangfuseCreds(BaseModel):
    base_url: str
    public_key: str
    secret_key: str


def creds_from_env() -> LangfuseCreds:
    """Read + validate the `LANGFUSE_*` env vars. Unlike the runtime's
    keyless-is-a-no-op gate, an explicit bootstrap with missing creds is a usage
    error, not a silent skip."""
    missing = [
        k
        for k in ("LANGFUSE_BASE_URL", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
        if not os.environ.get(k)
    ]
    if missing:
        raise SystemExit(
            "langfuse-bootstrap: missing env vars: "
            + ", ".join(missing)
            + ". Set them in .env (or run `just decrypt-env`) and retry."
        )
    return LangfuseCreds(
        base_url=os.environ["LANGFUSE_BASE_URL"].rstrip("/"),
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        secret_key=os.environ["LANGFUSE_SECRET_KEY"],
    )


def _state_path() -> Path:
    return Path(os.environ.get(_STATE_ENV, _DEFAULT_STATE_PATH))


def _load_state() -> dict[str, dict[str, str]]:
    path = _state_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        logger.warning("langfuse-bootstrap: unreadable state file %s, treating as empty", path)
        return {}


def _save_state(state: dict[str, dict[str, str]]) -> None:
    _state_path().write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")


def _existing_score_config_names(client: httpx.Client) -> set[str]:
    """Names of non-archived score configs on the server (paginated)."""
    names: set[str] = set()
    page = 1
    while True:
        resp = client.get(
            "/api/public/score-configs",
            params={"page": page, "limit": _SCORE_CONFIG_PAGE_LIMIT},
        )
        resp.raise_for_status()
        payload = resp.json()
        for item in payload.get("data", []):
            if not item.get("isArchived"):
                names.add(item["name"])
        meta = payload.get("meta", {})
        if page >= meta.get("totalPages", page):
            return names
        page += 1


def _resolve_project(client: httpx.Client) -> tuple[str, str]:
    """The (id, name) of the project the creds are scoped to. Langfuse API keys
    are per-project, so `GET /api/public/projects` returns exactly that one — its
    id is what disambiguates two projects sharing one server (base_url), so the
    widget state file must key on it, not on base_url alone."""
    resp = client.get("/api/public/projects")
    resp.raise_for_status()
    data = resp.json().get("data", [])
    if not data:
        raise SystemExit("langfuse-bootstrap: creds resolve to no project — check the key pair.")
    return data[0]["id"], data[0].get("name", data[0]["id"])


class ApplyResult(BaseModel):
    project_id: str = ""
    project_name: str = ""
    created_score_configs: list[str] = Field(default_factory=list)
    skipped_score_configs: list[str] = Field(default_factory=list)
    created_widgets: list[dict[str, str]] = Field(default_factory=list)  # {name, id, url}
    skipped_widgets: list[str] = Field(default_factory=list)


def apply(*, force: bool = False, client: httpx.Client | None = None) -> ApplyResult:
    """Create every score config + widget in this module that the target project
    (from `LANGFUSE_*` env) doesn't already have. Applies to a SINGLE project —
    the one the key pair is scoped to; run again with another project's keys to
    set that one up too. Idempotent; `force` recreates widgets even if the local
    state file already tracked them for this project.

    `client` is injectable so tests can drive it with `httpx.MockTransport`; in
    normal use it's built from the env creds."""
    creds = creds_from_env()
    owns_client = client is None
    if client is None:
        client = httpx.Client(
            base_url=creds.base_url,
            auth=(creds.public_key, creds.secret_key),
            timeout=_HTTP_TIMEOUT_SECONDS,
        )
    try:
        project_id, project_name = _resolve_project(client)
        result = ApplyResult(project_id=project_id, project_name=project_name)

        existing = _existing_score_config_names(client)
        for spec in SCORE_CONFIGS:
            if spec.name in existing:
                result.skipped_score_configs.append(spec.name)
                continue
            client.post("/api/public/score-configs", json=spec.request_body()).raise_for_status()
            result.created_score_configs.append(spec.name)

        state = _load_state()
        # Key on base_url + project id: two projects on one server share a
        # base_url, so keying on base_url alone would let the first project's
        # widgets mask the second's (it'd look "already created" and skip).
        server_widgets = state.setdefault(f"{creds.base_url}::{project_id}", {})
        for widget in WIDGETS:
            if widget.name in server_widgets and not force:
                result.skipped_widgets.append(widget.name)
                continue
            resp = client.post("/api/public/unstable/dashboard-widgets", json=widget.request_body())
            resp.raise_for_status()
            created = resp.json()
            server_widgets[widget.name] = created["id"]
            result.created_widgets.append(
                {
                    "name": widget.name,
                    "id": created["id"],
                    "url": created.get("url", ""),
                }
            )
        _save_state(state)
        return result
    finally:
        if owns_client:
            client.close()
