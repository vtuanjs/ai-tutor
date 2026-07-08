"""Repo-owned Langfuse monitoring (ai_tutor.observability.langfuse_monitoring):
the definitions match the score emitters, render to the API shapes, and apply()
is idempotent. All offline — apply() is driven through httpx.MockTransport, so
no real Langfuse server or network is touched (same "no keys, no network" rule
as the rest of the suite)."""

import json

import httpx
import pytest

from ai_tutor.observability import langfuse_monitoring as lm
from ai_tutor.tools.router import _ROUTER_DEGRADED_SCORE, RouterDegradedCause

_CREDS_ENV = {
    "LANGFUSE_BASE_URL": "https://lf.example.com",
    "LANGFUSE_PUBLIC_KEY": "pk-test",
    "LANGFUSE_SECRET_KEY": "sk-test",
}


@pytest.fixture
def creds_env(monkeypatch):
    for k, v in _CREDS_ENV.items():
        monkeypatch.setenv(k, v)


@pytest.fixture
def state_file(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    monkeypatch.setenv(lm._STATE_ENV, str(path))
    return path


# --- Drift guards: definitions must track the emitters ---


def test_score_names_match_emitters():
    # The router emitter and this module must agree on the score name, or the
    # widget filters would silently match nothing.
    assert lm.ROUTER_DEGRADED_SCORE == _ROUTER_DEGRADED_SCORE
    from ai_tutor.agents.ai_tutor.flows.tutor_flow import _TOOL_COMPLIANCE_SCORE

    assert lm.TOOL_COMPLIANCE_SCORE == _TOOL_COMPLIANCE_SCORE

    from ai_gateway.tracing import _COST_SCORE

    assert lm.COST_SCORE == _COST_SCORE

    from ai_tutor.agents.ai_tutor.flows.tutor_flow import _PROMPT_VERSION_SCORE

    assert lm.PROMPT_VERSION_SCORE == _PROMPT_VERSION_SCORE


def test_router_degraded_causes_match_enum():
    # Category labels must be exactly the emitted cause values, in enum order.
    assert lm.ROUTER_DEGRADED_CAUSES == tuple(c.value for c in RouterDegradedCause)


def test_widget_filters_reference_declared_scores():
    declared = {s.name for s in lm.SCORE_CONFIGS}
    for widget in lm.WIDGETS:
        name_filters = [f for f in widget.filters if f.column == "name"]
        assert name_filters, f"{widget.name} has no score-name filter"
        assert all(f.value in declared for f in name_filters)


# --- Request rendering ---


def test_categorical_score_config_body():
    spec = next(s for s in lm.SCORE_CONFIGS if s.name == lm.ROUTER_DEGRADED_SCORE)
    body = spec.request_body()
    assert body["dataType"] == "CATEGORICAL"
    assert body["categories"] == [
        {"label": "domain_catalog_error", "value": 0},
        {"label": "confirm_unavailable", "value": 1},
        {"label": "tool_catalog_error", "value": 2},
    ]
    assert "minValue" not in body  # numeric-only field omitted for categorical


def test_numeric_score_config_body():
    spec = next(s for s in lm.SCORE_CONFIGS if s.name == lm.TOOL_COMPLIANCE_SCORE)
    body = spec.request_body()
    assert body["dataType"] == "NUMERIC"
    assert body["minValue"] == 0.0 and body["maxValue"] == 1.0
    assert "categories" not in body


def test_widget_body_forces_chart_config_type():
    widget = lm.WIDGETS[0]
    body = widget.request_body()
    assert body["chartConfig"]["type"] == body["chartType"]
    assert body["dimensions"] == [{"field": "stringValue"}]
    assert body["metrics"] == [{"measure": "count", "agg": "count"}]
    assert body["filters"][0]["value"] == lm.ROUTER_DEGRADED_SCORE
    assert "key" not in body["filters"][0]  # None fields excluded


# --- apply(): idempotency, driven through a mock transport ---


class _FakeLangfuse:
    """Minimal in-memory Langfuse: records POSTs, serves the score-config list
    and the project the creds resolve to."""

    def __init__(self, existing_config_names=(), project_id="proj-tutor", project_name="ai-tutor"):
        self.config_names = list(existing_config_names)
        self.project_id = project_id
        self.project_name = project_name
        self.posted_configs: list[dict] = []
        self.posted_widgets: list[dict] = []
        self._widget_seq = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/api/public/projects":
            return httpx.Response(
                200, json={"data": [{"id": self.project_id, "name": self.project_name}]}
            )
        if request.method == "GET" and path == "/api/public/score-configs":
            data = [{"name": n, "isArchived": False} for n in self.config_names]
            return httpx.Response(200, json={"data": data, "meta": {"totalPages": 1}})
        if request.method == "POST" and path == "/api/public/score-configs":
            body = json.loads(request.content)
            self.posted_configs.append(body)
            self.config_names.append(body["name"])
            return httpx.Response(200, json={"id": f"cfg-{body['name']}", **body})
        if request.method == "POST" and path == "/api/public/unstable/dashboard-widgets":
            body = json.loads(request.content)
            self.posted_widgets.append(body)
            self._widget_seq += 1
            wid = f"widget-{self._widget_seq}"
            return httpx.Response(200, json={"id": wid, "url": f"https://lf/w/{wid}"})
        return httpx.Response(404, json={"path": path})

    def client(self) -> httpx.Client:
        return httpx.Client(
            base_url=_CREDS_ENV["LANGFUSE_BASE_URL"], transport=httpx.MockTransport(self.handler)
        )


def test_apply_creates_everything_on_a_fresh_server(creds_env, state_file):
    fake = _FakeLangfuse()
    result = lm.apply(client=fake.client())

    assert result.created_score_configs == [s.name for s in lm.SCORE_CONFIGS]
    assert not result.skipped_score_configs
    assert [w["name"] for w in result.created_widgets] == [w.name for w in lm.WIDGETS]
    assert len(fake.posted_widgets) == len(lm.WIDGETS)
    # Widget ids persisted to the state file, keyed by server URL + project id.
    state = json.loads(state_file.read_text())
    key = f"{_CREDS_ENV['LANGFUSE_BASE_URL']}::proj-tutor"
    assert set(state[key]) == {w.name for w in lm.WIDGETS}


def test_apply_skips_existing_score_configs(creds_env, state_file):
    fake = _FakeLangfuse(existing_config_names=[lm.ROUTER_DEGRADED_SCORE])
    result = lm.apply(client=fake.client())

    assert result.skipped_score_configs == [lm.ROUTER_DEGRADED_SCORE]
    remaining = [s.name for s in lm.SCORE_CONFIGS if s.name != lm.ROUTER_DEGRADED_SCORE]
    assert result.created_score_configs == remaining
    assert [b["name"] for b in fake.posted_configs] == remaining


def test_apply_is_idempotent_for_widgets_via_state(creds_env, state_file):
    # First run creates; a second run against the same server creates nothing.
    lm.apply(client=_FakeLangfuse().client())
    fake2 = _FakeLangfuse(existing_config_names=[s.name for s in lm.SCORE_CONFIGS])
    result = lm.apply(client=fake2.client())

    assert result.skipped_widgets == [w.name for w in lm.WIDGETS]
    assert fake2.posted_widgets == []


def test_apply_force_recreates_widgets(creds_env, state_file):
    lm.apply(client=_FakeLangfuse().client())
    fake2 = _FakeLangfuse(existing_config_names=[s.name for s in lm.SCORE_CONFIGS])
    result = lm.apply(client=fake2.client(), force=True)

    assert [w["name"] for w in result.created_widgets] == [w.name for w in lm.WIDGETS]
    assert len(fake2.posted_widgets) == len(lm.WIDGETS)


def test_apply_isolates_widget_state_per_project_on_one_server(creds_env, state_file):
    # Two projects share one base_url (LANGFUSE_BASE_URL). The second must still
    # get its own widgets — the first project's state must not mask it.
    lm.apply(client=_FakeLangfuse(project_id="proj-tutor").client())
    other = _FakeLangfuse(project_id="proj-marking", project_name="ai-marking")
    result = lm.apply(client=other.client())

    assert result.project_name == "ai-marking"
    assert [w["name"] for w in result.created_widgets] == [w.name for w in lm.WIDGETS]
    assert len(other.posted_widgets) == len(lm.WIDGETS)
    # State file now holds a separate entry per (base_url, project).
    state = json.loads(state_file.read_text())
    base = _CREDS_ENV["LANGFUSE_BASE_URL"]
    assert f"{base}::proj-tutor" in state and f"{base}::proj-marking" in state


def test_apply_missing_creds_is_a_usage_error(monkeypatch, state_file):
    for k in _CREDS_ENV:
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(SystemExit) as exc:
        lm.apply(client=_FakeLangfuse().client())
    assert "LANGFUSE_BASE_URL" in str(exc.value)
