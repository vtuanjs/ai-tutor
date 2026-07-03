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
