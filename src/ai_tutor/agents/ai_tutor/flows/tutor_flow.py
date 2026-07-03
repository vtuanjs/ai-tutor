"""Multi-step LLM orchestration for the tutor, kept out of graph.py so the
graph stays about routing, not business logic."""

from langchain_core.messages import SystemMessage

from ai_tutor.agents.ai_tutor.context import TutorContext
from ai_tutor.agents.ai_tutor.state import TutorState
from ai_tutor.gateway import AIGateway, get_gateway
from ai_tutor.modules.base import ModuleConfig
from ai_tutor.modules.hint import HintInput, HintModule, HintOutput
from ai_tutor.modules.solution import SolutionInput, SolutionModule, SolutionOutput


class TutorFlow:
    def __init__(self, state: TutorState, context: TutorContext, gateway: AIGateway | None = None):
        self.state = state
        self.context = context
        self.gateway = gateway or get_gateway()

    async def generate_hints(self) -> HintOutput:
        module = HintModule(
            ModuleConfig(
                model_chain=self.context.hint_model_chain,
                temperature=self.context.hint_temperature,
                system_prompt=self.context.hint_system_prompt,
            ),
            gateway=self.gateway,
        )
        return await module.run(
            HintInput(
                question=self.state.question or "",
                student_attempt=self.state.student_attempt,
            )
        )

    async def generate_solution(self) -> SolutionOutput:
        module = SolutionModule(
            ModuleConfig(
                model_chain=self.context.solution_model_chain,
                temperature=self.context.solution_temperature,
                system_prompt=self.context.solution_system_prompt,
            ),
            gateway=self.gateway,
        )
        return await module.run(SolutionInput(question=self.state.question or ""))

    async def chat_reply(self):
        """One conversational turn over the accumulated message history."""
        return await self.gateway.chat(
            [SystemMessage(content=self.context.chat_system_prompt), *self.state.messages],
            model_chain=self.context.chat_model_chain,
            temperature=self.context.chat_temperature,
        )
