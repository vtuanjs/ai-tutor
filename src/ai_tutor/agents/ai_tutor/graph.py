"""ai_tutor graph: a command router with one leaf node per capability.

The client calls the same thread repeatedly with different commands ("give me
hints", then later "show the solution"); LangGraph checkpointing keeps the
thread state between calls. Each node is a leaf — one capability per
invocation.

    START --routing_by_command--> chat | generate_hints | generate_solution --> END
"""

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from ai_tutor.agents.ai_tutor.context import TutorContext
from ai_tutor.agents.ai_tutor.flows.tutor_flow import TutorFlow
from ai_tutor.agents.ai_tutor.state import RoutingCommand, TutorState


def routing_by_command(state: TutorState) -> str:
    return state.routing_command.value


async def chat(state: TutorState, runtime: Runtime[TutorContext]) -> dict:
    flow = TutorFlow(state, runtime.context or TutorContext())
    reply = await flow.chat_reply()
    return {"messages": [reply]}


async def generate_hints(state: TutorState, runtime: Runtime[TutorContext]) -> dict:
    flow = TutorFlow(state, runtime.context or TutorContext())
    return {"hints": await flow.generate_hints()}


async def generate_solution(state: TutorState, runtime: Runtime[TutorContext]) -> dict:
    flow = TutorFlow(state, runtime.context or TutorContext())
    return {"solution": await flow.generate_solution()}


graph_builder = StateGraph(TutorState, context_schema=TutorContext)
graph_builder.add_node("chat", chat)
graph_builder.add_node("generate_hints", generate_hints)
graph_builder.add_node("generate_solution", generate_solution)

graph_builder.add_conditional_edges(
    START,
    routing_by_command,
    {
        RoutingCommand.CHAT.value: "chat",
        RoutingCommand.HINT.value: "generate_hints",
        RoutingCommand.SOLUTION.value: "generate_solution",
    },
)
graph_builder.add_edge("chat", END)
graph_builder.add_edge("generate_hints", END)
graph_builder.add_edge("generate_solution", END)

graph = graph_builder.compile()
