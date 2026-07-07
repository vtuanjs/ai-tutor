"""Admin-only REST surface for reviewing the `tool_escalations` audit trail
(`ai_tutor.tools.escalation`). Every route is gated by
`auth.get_current_admin`, so only an `ADMIN` account reaches it; the web
`/admin` area (`web/src/app/admin`) is the primary client. Thin
Depends-wiring over `storages.EscalationStore`, same shape as the rest of
`ai_tutor.api` — no business logic beyond mapping ORM rows to the wire
schemas and translating the not-found / duplicate-name cases to HTTP.
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.exc import IntegrityError

from ai_tutor.api.schemas import (
    EscalationDetail,
    EscalationPage,
    EscalationSummary,
    UpdateEscalationRequest,
)
from auth import get_current_admin
from storages import (
    EscalationStatus,
    EscalationStore,
    ToolEscalation,
    get_escalation_store_dep,
)

router = APIRouter(
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(get_current_admin)],
)

_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Escalation not found")

# Default page size for the admin escalation list, mirroring
# `service.DEFAULT_THREAD_LIST_LIMIT`'s role for the chat sidebar.
DEFAULT_ESCALATION_LIST_LIMIT = 20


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
