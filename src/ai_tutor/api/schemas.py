"""Request/response Pydantic models for the FastAPI surface (`api/app.py`) —
split out so route signatures and the service-layer logic that fills them in
(`api/service.py`) can both import the shapes without importing each other."""

from pydantic import BaseModel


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
