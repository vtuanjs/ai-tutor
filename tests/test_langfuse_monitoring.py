"""Repo-owned Langfuse monitoring (ai_tutor.observability.langfuse_monitoring):
the definitions match the score emitters, render to the API shapes, and apply()
is idempotent. All offline — apply() is driven through httpx.MockTransport, so
no real Langfuse server or network is touched (same "no keys, no network" rule
as the rest of the suite)."""

import json

import httpx
import pytest
from langfuse.api import LangfuseAPI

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


def test_project_scoped_evaluation_rules_reference_declared_evaluators():
    declared = {e.name for e in lm.CUSTOM_EVALUATORS}
    for rule in lm.EVALUATION_RULES:
        if rule.evaluator_scope == "project":
            assert rule.evaluator_name in declared, rule.name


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


def test_open_ended_categorical_score_config_sends_empty_categories():
    # PROMPT_VERSION_SCORE has no fixed label set (its value is a content
    # hash) — Langfuse's API 400s a CATEGORICAL config with no `categories`
    # key at all, so an empty list must still be sent.
    spec = next(s for s in lm.SCORE_CONFIGS if s.name == lm.PROMPT_VERSION_SCORE)
    body = spec.request_body()
    assert body["dataType"] == "CATEGORICAL"
    assert body["categories"] == []


def test_widget_body_forces_chart_config_type():
    widget = lm.WIDGETS[0]
    body = widget.request_body()
    assert body["chartConfig"]["type"] == body["chartType"]
    assert body["dimensions"] == [{"field": "stringValue"}]
    assert body["metrics"] == [{"measure": "count", "agg": "count"}]
    assert body["filters"][0]["value"] == lm.ROUTER_DEGRADED_SCORE
    assert "key" not in body["filters"][0]  # None fields excluded


def test_evaluator_request_is_boolean_scored():
    spec = next(e for e in lm.CUSTOM_EVALUATORS if e.name == "stays-on-topic")
    body = spec.request().dict(by_alias=True)
    assert body["outputDefinition"]["dataType"] == "BOOLEAN"
    assert "{{question}}" in body["prompt"] and "{{reply}}" in body["prompt"]


def test_evaluator_request_pins_an_explicit_model():
    # Langfuse 422s (evaluator_preflight_failed) creating an evaluator with no
    # modelConfig unless the project has a "default" eval model configured —
    # every evaluator here must pin one explicitly instead of relying on that.
    for spec in lm.CUSTOM_EVALUATORS:
        body = spec.request().dict(by_alias=True)
        assert body["modelConfig"] == {"provider": spec.model_provider, "model": spec.model_name}


def test_evaluation_rule_request_targets_the_right_span():
    spec = next(r for r in lm.EVALUATION_RULES if r.name == "hints-do-not-reveal-answer-live")
    body = spec.request().dict(by_alias=True)
    assert body["target"] == "observation"
    assert body["evaluator"] == {
        "name": "hints-do-not-reveal-answer",
        "scope": "project",
        "type": "llm_as_judge",
    }
    name_filter = next(f for f in body["filter"] if f["column"] == "name")
    assert name_filter["value"] == ["generate_hints"]
    assert {m["variable"]: m["source"] for m in body["mapping"]} == {
        "question": "input",
        "hints": "output",
    }


# --- apply(): idempotency, driven through a mock transport ---


class _FakeLangfuse:
    """Minimal in-memory Langfuse: records POSTs, serves the score-config/
    evaluator/evaluation-rule lists and the project the creds resolve to."""

    def __init__(
        self,
        existing_config_names=(),
        existing_evaluator_names=(),
        existing_evaluation_rule_names=(),
        project_id="proj-tutor",
        project_name="ai-tutor",
    ):
        self.config_names = list(existing_config_names)
        self.evaluator_names = list(existing_evaluator_names)
        self.evaluation_rule_names = list(existing_evaluation_rule_names)
        self.project_id = project_id
        self.project_name = project_name
        self.posted_configs: list[dict] = []
        self.posted_widgets: list[dict] = []
        self.posted_evaluators: list[dict] = []
        self.posted_evaluation_rules: list[dict] = []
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
        if request.method == "GET" and path == "/api/public/unstable/evaluators":
            data = [
                {
                    "id": f"eval-{n}",
                    "name": n,
                    "version": 1,
                    "scope": "project",
                    "type": "llm_as_judge",
                    "variables": [],
                    "prompt": "p",
                    "outputDefinition": {
                        "dataType": "BOOLEAN",
                        "reasoning": {"description": "r"},
                        "score": {"description": "s"},
                    },
                    "evaluationRuleCount": 0,
                    "createdAt": "2026-01-01T00:00:00Z",
                    "updatedAt": "2026-01-01T00:00:00Z",
                }
                for n in self.evaluator_names
            ]
            return httpx.Response(
                200,
                json={
                    "data": data,
                    "meta": {"page": 1, "limit": 100, "totalItems": len(data), "totalPages": 1},
                },
            )
        if request.method == "POST" and path == "/api/public/unstable/evaluators":
            body = json.loads(request.content)
            self.posted_evaluators.append(body)
            self.evaluator_names.append(body["name"])
            return httpx.Response(
                200,
                json={
                    "id": f"eval-{body['name']}",
                    "name": body["name"],
                    "version": 1,
                    "scope": "project",
                    "type": "llm_as_judge",
                    "variables": [],
                    "prompt": body["prompt"],
                    "outputDefinition": body["outputDefinition"],
                    "evaluationRuleCount": 0,
                    "createdAt": "2026-01-01T00:00:00Z",
                    "updatedAt": "2026-01-01T00:00:00Z",
                },
            )
        if request.method == "GET" and path == "/api/public/unstable/evaluation-rules":
            data = [
                {
                    "id": f"rule-{n}",
                    "name": n,
                    "evaluator": {
                        "id": f"eval-{n}",
                        "name": n,
                        "scope": "project",
                        "type": "llm_as_judge",
                    },
                    "target": "observation",
                    "enabled": True,
                    "status": "active",
                    "sampling": 1.0,
                    "filter": [],
                    "mapping": [],
                    "createdAt": "2026-01-01T00:00:00Z",
                    "updatedAt": "2026-01-01T00:00:00Z",
                }
                for n in self.evaluation_rule_names
            ]
            return httpx.Response(
                200,
                json={
                    "data": data,
                    "meta": {"page": 1, "limit": 100, "totalItems": len(data), "totalPages": 1},
                },
            )
        if request.method == "POST" and path == "/api/public/unstable/evaluation-rules":
            body = json.loads(request.content)
            self.posted_evaluation_rules.append(body)
            self.evaluation_rule_names.append(body["name"])
            return httpx.Response(
                200,
                json={
                    "id": f"rule-{body['name']}",
                    "name": body["name"],
                    "evaluator": {
                        "id": f"eval-{body['evaluator']['name']}",
                        "name": body["evaluator"]["name"],
                        "scope": body["evaluator"]["scope"],
                        "type": body["evaluator"].get("type", "llm_as_judge"),
                    },
                    "target": body["target"],
                    "enabled": body["enabled"],
                    "status": "active",
                    "sampling": body.get("sampling", 1.0),
                    "filter": body.get("filter", []),
                    "mapping": body["mapping"],
                    "createdAt": "2026-01-01T00:00:00Z",
                    "updatedAt": "2026-01-01T00:00:00Z",
                },
            )
        return httpx.Response(404, json={"path": path})

    def client(self) -> httpx.Client:
        return httpx.Client(
            base_url=_CREDS_ENV["LANGFUSE_BASE_URL"], transport=httpx.MockTransport(self.handler)
        )

    def api_client(self) -> LangfuseAPI:
        return LangfuseAPI(
            base_url=_CREDS_ENV["LANGFUSE_BASE_URL"],
            httpx_client=httpx.Client(transport=httpx.MockTransport(self.handler)),
        )


def test_apply_creates_everything_on_a_fresh_server(creds_env, state_file):
    fake = _FakeLangfuse()
    result = lm.apply(client=fake.client(), api_client=fake.api_client())

    assert result.created_score_configs == [s.name for s in lm.SCORE_CONFIGS]
    assert not result.skipped_score_configs
    assert [w["name"] for w in result.created_widgets] == [w.name for w in lm.WIDGETS]
    assert len(fake.posted_widgets) == len(lm.WIDGETS)
    assert result.created_evaluators == [e.name for e in lm.CUSTOM_EVALUATORS]
    assert not result.skipped_evaluators
    assert result.created_evaluation_rules == [r.name for r in lm.EVALUATION_RULES]
    assert not result.skipped_evaluation_rules
    assert len(fake.posted_evaluators) == len(lm.CUSTOM_EVALUATORS)
    assert len(fake.posted_evaluation_rules) == len(lm.EVALUATION_RULES)
    # Widget ids persisted to the state file, keyed by server URL + project id.
    state = json.loads(state_file.read_text())
    key = f"{_CREDS_ENV['LANGFUSE_BASE_URL']}::proj-tutor"
    assert set(state[key]) == {w.name for w in lm.WIDGETS}


def test_apply_skips_existing_score_configs(creds_env, state_file):
    fake = _FakeLangfuse(existing_config_names=[lm.ROUTER_DEGRADED_SCORE])
    result = lm.apply(client=fake.client(), api_client=fake.api_client())

    assert result.skipped_score_configs == [lm.ROUTER_DEGRADED_SCORE]
    remaining = [s.name for s in lm.SCORE_CONFIGS if s.name != lm.ROUTER_DEGRADED_SCORE]
    assert result.created_score_configs == remaining
    assert [b["name"] for b in fake.posted_configs] == remaining


def test_apply_skips_existing_evaluators_and_evaluation_rules(creds_env, state_file):
    skip_rule = lm.EVALUATION_RULES[0].name
    fake = _FakeLangfuse(
        existing_evaluator_names=["hints-do-not-reveal-answer"],
        existing_evaluation_rule_names=[skip_rule],
    )
    result = lm.apply(client=fake.client(), api_client=fake.api_client())

    assert result.skipped_evaluators == ["hints-do-not-reveal-answer"]
    assert result.created_evaluators == ["stays-on-topic"]
    assert result.skipped_evaluation_rules == [skip_rule]
    remaining_rules = [r.name for r in lm.EVALUATION_RULES if r.name != skip_rule]
    assert result.created_evaluation_rules == remaining_rules


def test_apply_is_idempotent_for_widgets_via_state(creds_env, state_file):
    # First run creates; a second run against the same server creates nothing.
    fake1 = _FakeLangfuse()
    lm.apply(client=fake1.client(), api_client=fake1.api_client())
    fake2 = _FakeLangfuse(
        existing_config_names=[s.name for s in lm.SCORE_CONFIGS],
        existing_evaluator_names=[e.name for e in lm.CUSTOM_EVALUATORS],
        existing_evaluation_rule_names=[r.name for r in lm.EVALUATION_RULES],
    )
    result = lm.apply(client=fake2.client(), api_client=fake2.api_client())

    assert result.skipped_widgets == [w.name for w in lm.WIDGETS]
    assert fake2.posted_widgets == []
    assert result.skipped_evaluators == [e.name for e in lm.CUSTOM_EVALUATORS]
    assert result.skipped_evaluation_rules == [r.name for r in lm.EVALUATION_RULES]


def test_apply_force_recreates_widgets(creds_env, state_file):
    fake1 = _FakeLangfuse()
    lm.apply(client=fake1.client(), api_client=fake1.api_client())
    fake2 = _FakeLangfuse(existing_config_names=[s.name for s in lm.SCORE_CONFIGS])
    result = lm.apply(client=fake2.client(), api_client=fake2.api_client(), force=True)

    assert [w["name"] for w in result.created_widgets] == [w.name for w in lm.WIDGETS]
    assert len(fake2.posted_widgets) == len(lm.WIDGETS)


def test_apply_isolates_widget_state_per_project_on_one_server(creds_env, state_file):
    # Two projects share one base_url (LANGFUSE_BASE_URL). The second must still
    # get its own widgets — the first project's state must not mask it.
    first = _FakeLangfuse(project_id="proj-tutor")
    lm.apply(client=first.client(), api_client=first.api_client())
    other = _FakeLangfuse(project_id="proj-marking", project_name="ai-marking")
    result = lm.apply(client=other.client(), api_client=other.api_client())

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
    fake = _FakeLangfuse()
    with pytest.raises(SystemExit) as exc:
        lm.apply(client=fake.client(), api_client=fake.api_client())
    assert "LANGFUSE_BASE_URL" in str(exc.value)
