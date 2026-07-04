"""Shared state for the ai_tutor graph.

The graph is a command router: the client sets `routing_command` and the
fields that command needs; each invocation runs exactly one capability node.
Checkpointing keeps the thread's state (question, hints so far, chat history)
across invocations, so a client can ask for hints and later the solution on
the same thread.
"""

import enum
from typing import Annotated, Any

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, model_validator

from ai_tutor.modules.hint import HintOutput
from ai_tutor.modules.solution import SolutionOutput


class RoutingCommand(str, enum.Enum):
    CHAT = "chat"
    HINT = "hint"
    SOLUTION = "solution"


class TutorState(BaseModel):
    routing_command: RoutingCommand = RoutingCommand.CHAT

    # Set by the client.
    question: str | None = None
    student_attempt: str | None = None
    # A `data:` URI for an image of the question (hint/solution commands
    # only). Hydrated by api/app.py from storages.ObjectStore before
    # invocation — safe to carry here since hint/solution state, unlike
    # chat's `messages`, is never checkpointed.
    question_image_url: str | None = None

    # Free-form tutoring conversation (used by the "chat" command).
    messages: Annotated[list[Any], add_messages] = Field(default_factory=list)
    # Rolling summary of turns condensed out of `messages` (see
    # ai_tutor.agents.ai_tutor.memory.condense_history). Plain overwrite
    # (no reducer) — each turn's summary replaces the last, persisted by the
    # checkpointer like everything else on this state.
    chat_summary: str | None = None

    # Outputs, persisted on the thread by the checkpointer.
    hints: HintOutput | None = None
    solution: SolutionOutput | None = None

    @model_validator(mode="after")
    def validate_command_requirements(self) -> "TutorState":
        if self.routing_command in (RoutingCommand.HINT, RoutingCommand.SOLUTION):
            if not self.question:
                raise ValueError(f"Command '{self.routing_command.value}' requires 'question'")
        if self.routing_command is RoutingCommand.CHAT and not self.messages:
            raise ValueError("Command 'chat' requires at least one message")
        return self
