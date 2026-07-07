"""Request/response Pydantic models for the FastAPI surface (`api/app.py`) —
split out so route signatures and the service-layer logic that fills them in
(`api/service.py`) can both import the shapes without importing each other."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from storages import EscalationStatus


class QuestionRequest(BaseModel):
    question: str
    student_attempt: str | None = None
    # Path returned by POST /files, e.g. "/files/<key>" — a photo of the
    # question, not of the student's attempt.
    image_path: str | None = None


class ChatRequest(BaseModel):
    message: str
    thread_id: str | None = None
    # Path returned by POST /files, e.g. "/files/<key>".
    image_path: str | None = None


class RenameThreadRequest(BaseModel):
    title: str


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatThreadSummary(BaseModel):
    thread_id: str
    title: str
    created_at: str
    pinned: bool


class ChatThreadPage(BaseModel):
    threads: list[ChatThreadSummary]
    has_more: bool


class ChatThreadDetail(BaseModel):
    thread_id: str
    messages: list[ChatMessage]
    has_more: bool
    # Pass back as `before` to fetch the next (older) page; `None` once
    # `has_more` is False.
    next_before: int | None = None


class EscalationSummary(BaseModel):
    """Row shape for the `/admin` escalation list — enough to triage without
    the full reply payload (`model_dump`ed from `storages.ToolEscalation`)."""

    id: str
    tool_domain: str
    source: str
    name: str | None
    status: EscalationStatus
    question: str
    created_at: datetime
    promoted_at: datetime | None


class EscalationDetail(EscalationSummary):
    """Full escalation for the detail page — adds the generated reply and the
    tracing/provenance fields the summary omits."""

    # `model_chain` collides with pydantic v2's protected `model_` namespace;
    # this row mirrors the DB column name rather than renaming the wire field.
    model_config = ConfigDict(protected_namespaces=())

    model_chain: list[str]
    thinking_budget_tokens: int
    reply_schema: str
    reply_payload: dict
    thread_id: str | None
    user_id: int | None
    request_id: str | None


class EscalationPage(BaseModel):
    items: list[EscalationSummary]
    has_more: bool


class UpdateEscalationRequest(BaseModel):
    """Admin edit of a triaged escalation — both fields optional so the client
    can PATCH just the name or just the status."""

    name: str | None = None
    status: EscalationStatus | None = None
