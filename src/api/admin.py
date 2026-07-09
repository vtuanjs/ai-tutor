"""Admin-only REST surface for reviewing the `tool_escalations` audit trail
(`ai_tutor.tools.escalation`), running golden-set evals (`ai_tutor.evals`),
and browsing OTel sessions/traces (`observability.otel`, ADR 0008)
from the dashboard. Every route is gated by `auth.get_current_admin`, so only
an `ADMIN` account reaches it; the web `/admin` area (`web/src/app/admin`) is
the primary client. Thin Depends-wiring over `storages` Protocols, same shape
throughout `api` — no business logic beyond mapping ORM rows to the
wire schemas and translating the not-found / duplicate-name cases to HTTP.
"""

import logging
from typing import Sequence

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy.exc import IntegrityError

from ai_gateway.settings import known_model_ids
from api.schemas import (
    EscalationDetail,
    EscalationPage,
    EscalationSummary,
    EvalCaseHistoryEntry,
    EvalCaseHistoryResponse,
    EvalCaseResultSummary,
    EvalCaseStatusPage,
    EvalCaseStatusSummary,
    EvalCaseStatusValue,
    EvalCaseSummary,
    EvalModelsResponse,
    EvalRunDetail,
    EvalRunPage,
    EvalRunSummary,
    EvalSuiteSummary,
    ScoreSummary,
    SessionDetail,
    SessionPage,
    SessionSummary,
    SpanPage,
    SpanSummary,
    TriggerEvalRunRequest,
    UpdateEscalationRequest,
)
from ai_tutor.evals.catalog import case_from_row
from ai_tutor.evals.runner import (
    DEFAULT_EVAL_CONCURRENCY,
    EvalCase,
    persist_run_results,
    run_golden_set,
    select_cases,
    single_model_context,
)
from auth import get_current_admin
from pkg.utils import naive_utcnow, uuid7
from storages import (
    EscalationStatus,
    EscalationStore,
    EvalCatalogStore,
    EvalRun,
    EvalRunStore,
    SessionStore,
    SpanKind,
    ToolEscalation,
    TraceSession,
    TraceSessionKind,
    TraceStore,
    User,
    UserStore,
    get_escalation_store_dep,
    get_eval_catalog_store_dep,
    get_eval_run_store,
    get_eval_run_store_dep,
    get_session_store_dep,
    get_trace_store_dep,
    get_user_store,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(get_current_admin)],
)

_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Escalation not found")
_SUITE_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Eval suite not found")
_RUN_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Eval run not found")
_SESSION_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Session not found")

# Default page size for the admin escalation list, mirroring
# `service.DEFAULT_THREAD_LIST_LIMIT`'s role for the chat sidebar.
DEFAULT_ESCALATION_LIST_LIMIT = 20
DEFAULT_EVAL_RUN_LIST_LIMIT = 20
DEFAULT_EVAL_CASE_LIST_LIMIT = 20
DEFAULT_SESSION_LIST_LIMIT = 20
DEFAULT_SPAN_LIST_LIMIT = 50


def _to_detail(row: ToolEscalation) -> EscalationDetail:
    return EscalationDetail.model_validate(row, from_attributes=True)


@router.get("/escalations", response_model=EscalationPage)
async def list_escalations(
    status_filter: EscalationStatus | None = Query(None, alias="status"),
    source: str | None = Query(None),
    tool_domain: str | None = Query(None),
    limit: int = Query(DEFAULT_ESCALATION_LIST_LIMIT, ge=1, le=100),
    offset: int = Query(0, ge=0),
    store: EscalationStore = Depends(get_escalation_store_dep),
) -> EscalationPage:
    rows, has_more = await store.list_all(
        status=status_filter, source=source, tool_domain=tool_domain, limit=limit, offset=offset
    )
    items = [EscalationSummary.model_validate(row, from_attributes=True) for row in rows]
    return EscalationPage(items=items, has_more=has_more)


@router.get("/escalations/{escalation_id}", response_model=EscalationDetail)
async def get_escalation(
    escalation_id: str,
    store: EscalationStore = Depends(get_escalation_store_dep),
) -> EscalationDetail:
    row = await store.get(escalation_id)
    if row is None:
        raise _NOT_FOUND
    return _to_detail(row)


@router.patch("/escalations/{escalation_id}", response_model=EscalationDetail)
async def update_escalation(
    escalation_id: str,
    body: UpdateEscalationRequest,
    store: EscalationStore = Depends(get_escalation_store_dep),
) -> EscalationDetail:
    try:
        row = await store.update(escalation_id, name=body.name, status=body.status)
    except IntegrityError as exc:
        # `name` is unique — a clash is a client error, not a 500.
        raise HTTPException(
            status.HTTP_409_CONFLICT, detail="An escalation with that name already exists"
        ) from exc
    if row is None:
        raise _NOT_FOUND
    return _to_detail(row)


async def _run_eval_background(
    run_id: str, cases: list[EvalCase], *, model: str | None, judge_model: str | None
) -> None:
    """Executes an admin-triggered run after the response is sent
    (`BackgroundTasks`) and persists the outcome. Opens its own DB session
    via the context-manager store factories (`get_eval_run_store`), not the
    request-scoped `_dep` ones — the request that started this is long gone
    by the time a live-model run finishes (`storages.providers`'s own
    reasoning for offering both forms). A run that errors outright (not a
    single failed case, but the whole `run_golden_set` call raising) is
    marked `ERROR` rather than left `RUNNING` forever."""
    context = single_model_context(model) if model else None
    judge_chain = [judge_model] if judge_model else None
    try:
        results = await run_golden_set(
            cases,
            context=context,
            judge_model_chain=judge_chain,
            concurrency=min(DEFAULT_EVAL_CONCURRENCY, len(cases)),
            eval_run_id=run_id,
        )
    except Exception:  # noqa: BLE001 — a run must end up DONE or ERROR, never stuck RUNNING
        logger.exception("eval run %s failed", run_id)
        async with get_eval_run_store() as store:
            await store.finish_run(
                run_id,
                status="ERROR",
                passed_count=0,
                total_count=len(cases),
                criterion_means={},
                ended_at=naive_utcnow(),
            )
        return
    async with get_eval_run_store() as store:
        await persist_run_results(run_id, results, run_store=store)


@router.get("/evals/suites", response_model=list[EvalSuiteSummary])
async def list_eval_suites(
    store: EvalCatalogStore = Depends(get_eval_catalog_store_dep),
) -> list[EvalSuiteSummary]:
    rows = await store.list_suites()
    return [EvalSuiteSummary.model_validate(row, from_attributes=True) for row in rows]


@router.get("/evals/suites/{suite_id}/cases", response_model=list[EvalCaseSummary])
async def list_eval_suite_cases(
    suite_id: str,
    store: EvalCatalogStore = Depends(get_eval_catalog_store_dep),
) -> list[EvalCaseSummary]:
    suite = await store.get_suite(suite_id)
    if suite is None:
        raise _SUITE_NOT_FOUND
    rows = await store.cases_for_suite(suite_id)
    return [EvalCaseSummary.model_validate(row, from_attributes=True) for row in rows]


@router.get("/evals/models", response_model=EvalModelsResponse)
async def list_eval_models() -> EvalModelsResponse:
    return EvalModelsResponse(models=known_model_ids())


@router.post("/evals/runs", response_model=EvalRunSummary, status_code=status.HTTP_202_ACCEPTED)
async def trigger_eval_run(
    body: TriggerEvalRunRequest,
    background_tasks: BackgroundTasks,
    current_admin: User = Depends(get_current_admin),
    catalog_store: EvalCatalogStore = Depends(get_eval_catalog_store_dep),
    run_store: EvalRunStore = Depends(get_eval_run_store_dep),
) -> EvalRunSummary:
    suite = await catalog_store.get_suite(body.suite_id)
    if suite is None:
        raise _SUITE_NOT_FOUND
    rows = await catalog_store.cases_for_suite(body.suite_id)
    cases = [case_from_row(row) for row in rows]
    if body.case_ids:
        try:
            cases = select_cases(cases, ",".join(body.case_ids))
        except ValueError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not cases:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Suite has no cases to run")

    run = await run_store.create_run(
        EvalRun(
            id=uuid7(),
            suite_id=body.suite_id,
            triggered_by=current_admin.id,
            model=body.model,
            judge_model=body.judge_model,
            case_ids=list(body.case_ids) if body.case_ids else None,
            status="RUNNING",
            started_at=naive_utcnow(),
        )
    )
    background_tasks.add_task(
        _run_eval_background, run.id, cases, model=body.model, judge_model=body.judge_model
    )
    return EvalRunSummary.model_validate(run, from_attributes=True)


@router.get("/evals/runs", response_model=EvalRunPage)
async def list_eval_runs(
    suite_id: str | None = Query(None),
    limit: int = Query(DEFAULT_EVAL_RUN_LIST_LIMIT, ge=1, le=100),
    offset: int = Query(0, ge=0),
    store: EvalRunStore = Depends(get_eval_run_store_dep),
) -> EvalRunPage:
    rows, has_more = await store.list_runs(suite_id=suite_id, limit=limit, offset=offset)
    items = [EvalRunSummary.model_validate(row, from_attributes=True) for row in rows]
    return EvalRunPage(items=items, has_more=has_more)


@router.get("/evals/runs/{run_id}", response_model=EvalRunDetail)
async def get_eval_run(
    run_id: str,
    store: EvalRunStore = Depends(get_eval_run_store_dep),
) -> EvalRunDetail:
    run = await store.get_run(run_id)
    if run is None:
        raise _RUN_NOT_FOUND
    results = await store.results_for_run(run_id)
    return EvalRunDetail(
        **EvalRunSummary.model_validate(run, from_attributes=True).model_dump(),
        results=[EvalCaseResultSummary.model_validate(r, from_attributes=True) for r in results],
    )


@router.get("/evals/suites/{suite_id}/case-statuses", response_model=EvalCaseStatusPage)
async def list_eval_case_statuses(
    suite_id: str,
    limit: int = Query(DEFAULT_EVAL_CASE_LIST_LIMIT, ge=1, le=200),
    offset: int = Query(0, ge=0),
    catalog_store: EvalCatalogStore = Depends(get_eval_catalog_store_dep),
    run_store: EvalRunStore = Depends(get_eval_run_store_dep),
) -> EvalCaseStatusPage:
    suite = await catalog_store.get_suite(suite_id)
    if suite is None:
        raise _SUITE_NOT_FOUND
    rows = await catalog_store.cases_for_suite(suite_id)
    page_rows = rows[offset : offset + limit]
    has_more = offset + limit < len(rows)
    # Status is derived from every run of the suite regardless of which page
    # of cases is being rendered — cheap enough at golden-set scale, and
    # keeps the store method's shape (whole-suite) simple.
    statuses = await run_store.case_statuses_for_suite(suite_id)

    items = []
    for row in page_rows:
        entry = statuses.by_case_id.get(row.case_id)
        in_progress = statuses.all_in_progress or row.case_id in statuses.running_case_ids
        if entry is None:
            status_value = (
                EvalCaseStatusValue.RUNNING if in_progress else EvalCaseStatusValue.NEVER_RUN
            )
            last_run_id = last_run_started_at = last_passed = last_model = None
        else:
            status_value = (
                EvalCaseStatusValue.RUNNING
                if in_progress
                else EvalCaseStatusValue.PASSED
                if entry.latest_result.passed
                else EvalCaseStatusValue.FAILED
            )
            last_run_id = entry.latest_run.id
            last_run_started_at = entry.latest_run.started_at
            last_passed = entry.latest_result.passed
            last_model = entry.latest_result.model
        items.append(
            EvalCaseStatusSummary(
                id=row.id,
                case_id=row.case_id,
                task=row.task,
                question=row.question,
                expected_tool=row.expected_tool,
                criteria=row.criteria,
                status=status_value,
                last_run_id=last_run_id,
                last_run_started_at=last_run_started_at,
                last_passed=last_passed,
                last_model=last_model,
            )
        )
    return EvalCaseStatusPage(items=items, has_more=has_more)


@router.get(
    "/evals/suites/{suite_id}/cases/{case_id}/history", response_model=EvalCaseHistoryResponse
)
async def get_eval_case_history(
    suite_id: str,
    case_id: str,
    catalog_store: EvalCatalogStore = Depends(get_eval_catalog_store_dep),
    run_store: EvalRunStore = Depends(get_eval_run_store_dep),
) -> EvalCaseHistoryResponse:
    suite = await catalog_store.get_suite(suite_id)
    if suite is None:
        raise _SUITE_NOT_FOUND
    pairs = await run_store.history_for_case(suite_id, case_id)
    entries = [
        EvalCaseHistoryEntry(
            run_id=run.id,
            run_status=run.status,
            model=run.model,
            judge_model=run.judge_model,
            started_at=run.started_at,
            ended_at=run.ended_at,
            passed=result.passed,
            scores=result.scores,
            duration_ms=result.duration_ms,
            notes=result.notes,
            session_id=result.session_id,
        )
        for run, result in pairs
    ]
    return EvalCaseHistoryResponse(case_id=case_id, entries=entries)


def _with_aggregate(summary: SessionSummary, aggregate: dict | None) -> SessionSummary:
    """Overlay real span/cost/token totals (computed live from `trace_spans`)
    onto a `SessionSummary` built from `TraceSession`'s own roll-up columns,
    which are always `None`/`0` — see `TraceStore.aggregate_for_sessions`."""
    if aggregate is None:
        return summary.model_copy(update={"span_count": 0})
    return summary.model_copy(update=aggregate)


async def _emails_by_user_id(
    user_store: UserStore, rows: Sequence[TraceSession], /
) -> dict[int, str]:
    """Resolve `TraceSession.user_id` -> email for a page of rows —
    `TraceSession` only stores the id, so the `/admin` list/detail views
    join it against `users` themselves rather than the store returning a
    denormalized email column."""
    user_ids = {row.user_id for row in rows if row.user_id is not None}
    users = await user_store.get_by_ids(list(user_ids))
    return {user.id: user.email for user in users}


@router.get("/sessions", response_model=SessionPage)
async def list_sessions(
    kind: TraceSessionKind | None = Query(None),
    user_id: int | None = Query(None),
    thread_id: str | None = Query(None),
    user_email: str | None = Query(None),
    limit: int = Query(DEFAULT_SESSION_LIST_LIMIT, ge=1, le=100),
    offset: int = Query(0, ge=0),
    session_store: SessionStore = Depends(get_session_store_dep),
    trace_store: TraceStore = Depends(get_trace_store_dep),
    user_store: UserStore = Depends(get_user_store),
) -> SessionPage:
    rows, has_more = await session_store.list(
        kind=kind,
        user_id=user_id,
        thread_id=thread_id,
        user_email=user_email,
        limit=limit,
        offset=offset,
    )
    aggregates = await trace_store.aggregate_for_sessions([row.id for row in rows])
    emails = await _emails_by_user_id(user_store, rows)
    items = [
        _with_aggregate(
            SessionSummary.model_validate(row, from_attributes=True).model_copy(
                update={"user_email": emails.get(row.user_id)}
            ),
            aggregates.get(row.id),
        )
        for row in rows
    ]
    return SessionPage(items=items, has_more=has_more)


@router.get("/sessions/{session_id}", response_model=SessionDetail)
async def get_session_detail(
    session_id: str,
    session_store: SessionStore = Depends(get_session_store_dep),
    trace_store: TraceStore = Depends(get_trace_store_dep),
    user_store: UserStore = Depends(get_user_store),
) -> SessionDetail:
    session = await session_store.get(session_id)
    if session is None:
        raise _SESSION_NOT_FOUND
    spans = await trace_store.spans_for_session(session_id)
    scores = await trace_store.scores_for_session(session_id)
    aggregates = await trace_store.aggregate_for_sessions([session_id])
    emails = await _emails_by_user_id(user_store, [session])
    summary = _with_aggregate(
        SessionSummary.model_validate(session, from_attributes=True).model_copy(
            update={"user_email": emails.get(session.user_id)}
        ),
        aggregates.get(session_id),
    )
    return SessionDetail(
        **summary.model_dump(),
        spans=[SpanSummary.model_validate(row, from_attributes=True) for row in spans],
        scores=[ScoreSummary.model_validate(row, from_attributes=True) for row in scores],
    )


@router.get("/spans", response_model=SpanPage)
async def list_spans(
    kind: SpanKind | None = Query(None),
    limit: int = Query(DEFAULT_SPAN_LIST_LIMIT, ge=1, le=200),
    offset: int = Query(0, ge=0),
    trace_store: TraceStore = Depends(get_trace_store_dep),
) -> SpanPage:
    """Flat, cross-session observation list — Langfuse's "Tracing" table.
    One row per span (chat_reply, tool_call, a model attempt, ...), not per
    trace/session; `SpanSummary.session_id` links a row back to its trace
    (`GET /admin/sessions/{id}`)."""
    rows, has_more = await trace_store.list_spans(kind=kind, limit=limit, offset=offset)
    items = [SpanSummary.model_validate(row, from_attributes=True) for row in rows]
    return SpanPage(items=items, has_more=has_more)
