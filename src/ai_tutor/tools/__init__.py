"""Tools layer: external capabilities the model can request during a call.

Each tool is a LangChain `@tool` with a typed schema and a description that
doubles as its selection prompt. Tools register here by name; which tools a
task gets is config (ai_tutor.settings.TutorSettings.task_tools), not code —
so a capability can be given or denied a tool without touching the flow.

The model only *requests* a call; execution happens in TutorFlow's bounded
tool loop, and this registry is the whitelist — a hallucinated tool name
resolves to nothing.
"""

from langchain_core.tools import BaseTool

from ai_tutor.tools.math_tools import calculate, solve_equation

TOOL_REGISTRY: dict[str, BaseTool] = {tool.name: tool for tool in (calculate, solve_equation)}


def resolve_tools(names: list[str] | None) -> list[BaseTool]:
    """Map configured tool names to tools, ignoring unknown names."""
    if not names:
        return []
    return [TOOL_REGISTRY[name] for name in names if name in TOOL_REGISTRY]


__all__ = ["TOOL_REGISTRY", "resolve_tools", "calculate", "solve_equation"]
