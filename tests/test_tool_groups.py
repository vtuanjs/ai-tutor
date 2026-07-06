"""Tests wiring the tool groups into the registry and default task config."""

from ai_tutor.settings import TutorSettings
from ai_tutor.task_type import TaskType
from ai_tutor.tools import GROUP_TOOLS, TOOL_REGISTRY, resolve_tools
from ai_tutor.tools.chemistry.agent import _AGENT as chemistry_agent
from ai_tutor.tools.datetime.agent import _AGENT as datetime_agent
from ai_tutor.tools.math.agent import _AGENT as math_agent
from ai_tutor.tools.measurement.agent import _AGENT as measurement_agent
from ai_tutor.tools.physics.agent import _AGENT as physics_agent
from ai_tutor.tools.quant.agent import _AGENT as quant_agent
from ai_tutor.tools.text.agent import _AGENT as text_agent

_EXPECTED_GROUP_NAMES = {
    "math_tools_agent",
    "text_tools_agent",
    "measurement_tools_agent",
    "quant_tools_agent",
    "datetime_tools_agent",
    "physics_tools_agent",
    "chemistry_tools_agent",
    "escalation_tools_agent",
}


class TestGroupTools:
    def test_group_tool_names(self):
        assert {t.name for t in GROUP_TOOLS} == _EXPECTED_GROUP_NAMES

    def test_group_tools_take_a_single_query_argument(self):
        for group_tool in GROUP_TOOLS:
            assert set(group_tool.args) == {"query"}

    def test_every_group_tool_has_a_selection_docstring(self):
        for group_tool in GROUP_TOOLS:
            assert group_tool.description
            assert "Example:" in group_tool.description


class TestRegistryContainsRawAndGroupTools:
    def test_group_tools_registered(self):
        assert _EXPECTED_GROUP_NAMES <= set(TOOL_REGISTRY)

    def test_raw_tools_still_registered_for_group_internal_use(self):
        assert {"calculate", "reverse_string", "convert_length", "descriptive_stats"} <= set(
            TOOL_REGISTRY
        )

    def test_no_name_collisions_between_raw_and_group_tools(self):
        assert len(TOOL_REGISTRY) == len({t.name for t in TOOL_REGISTRY.values()})

    def test_resolve_ignores_unknown_names(self):
        tools = resolve_tools(["math_tools_agent", "not_a_tool"])
        assert [t.name for t in tools] == ["math_tools_agent"]

    def test_resolve_empty(self):
        assert resolve_tools(None) == []
        assert resolve_tools([]) == []


class TestGroupCoverage:
    def test_group_tool_names_do_not_overlap(self):
        agents = [
            math_agent,
            text_agent,
            measurement_agent,
            quant_agent,
            datetime_agent,
            physics_agent,
            chemistry_agent,
        ]
        seen: set[str] = set()
        for agent in agents:
            names = set(agent._by_name)
            assert not (names & seen), f"{agent.name} overlaps with another group"
            seen |= names

    def test_every_grouped_tool_is_in_the_registry(self):
        agents = [
            math_agent,
            text_agent,
            measurement_agent,
            quant_agent,
            datetime_agent,
            physics_agent,
            chemistry_agent,
        ]
        for agent in agents:
            assert set(agent._by_name) <= set(TOOL_REGISTRY)


class TestChatDefaultToolsAreGroupTools:
    def test_chat_gets_exactly_the_group_tools(self):
        settings = TutorSettings(_env_file=None)
        assert set(settings.tools_for(TaskType.CHAT)) == _EXPECTED_GROUP_NAMES
