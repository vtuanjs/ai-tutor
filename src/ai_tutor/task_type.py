"""Task identifiers for per-task model routing.

Each capability ai_tutor serves (chat, hints, solutions, ...) can be pinned
to its own model chain via ai_tutor.settings.TutorSettings. New capabilities
register here instead of introducing another ad hoc string scattered across
the codebase.
"""

from enum import Enum


class TaskType(str, Enum):
    CHAT = "chat"
    HINT = "hint"
    SOLUTION = "solution"
    # Not a user-facing capability: the LLM-as-judge scoring eval criteria
    # (ai_tutor.modules.judge). Registered here so its model chain routes
    # through the same config as everything else.
    JUDGE = "judge"
    # Not a user-facing capability: rolling chat-history summarization
    # (ai_tutor.modules.summary), called from TutorFlow.chat_reply.
    MEMORY = "memory"
    # Not a user-facing capability of its own: the escalation tool domain's
    # stronger-model, thinking-mode fallback when no domain tool domain
    # covers a computational question (ai_tutor.tools.escalation).
    ESCALATION = "escalation"
    # Not a user-facing capability of its own: the Layer-1 intent classifier
    # of the 2-layer tool router (ai_tutor.modules.router / ai_tutor.tools.
    # router) that picks which tool domain a request belongs to. A fast, cheap
    # classification task — routed through the LIGHT tier by default.
    ROUTER = "router"
