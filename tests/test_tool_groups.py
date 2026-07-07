"""Tests wiring the tool registry, the (now taxonomy-only) group tool names,
and the default task config."""

from ai_tutor.settings import TutorSettings
from ai_tutor.task_type import TaskType
from ai_tutor.tools import (
    GROUP_TOOL_NAME_TO_GROUP,
    GROUP_TOOLS,
    RAW_TOOLS_BY_GROUP,
    TOOL_REGISTRY,
    resolve_tools,
)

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

_EXPECTED_TAXONOMY_NAMES = _EXPECTED_GROUP_NAMES - {"escalation_tools_agent"}


class TestGroupTools:
    def test_only_escalation_is_a_real_group_tool(self):
        # Every other domain's "group tool name" is a taxonomy label only
        # (see GROUP_TOOL_NAME_TO_GROUP) — no bindable tool behind it anymore.
        assert {t.name for t in GROUP_TOOLS} == {"escalation_tools_agent"}

    def test_group_tools_take_a_single_query_argument(self):
        for group_tool in GROUP_TOOLS:
            assert set(group_tool.args) == {"query"}

    def test_every_group_tool_has_a_selection_docstring(self):
        for group_tool in GROUP_TOOLS:
            assert group_tool.description
            assert "Example:" in group_tool.description

    def test_taxonomy_names_map_to_groups(self):
        assert set(GROUP_TOOL_NAME_TO_GROUP) == _EXPECTED_TAXONOMY_NAMES


class TestRegistryContainsRawAndGroupTools:
    def test_escalation_group_tool_registered(self):
        assert "escalation_tools_agent" in TOOL_REGISTRY

    def test_taxonomy_only_names_are_not_registered(self):
        # A taxonomy label (e.g. "math_tools_agent") no longer resolves to a
        # bindable tool — only its domain's raw tools do.
        assert not (_EXPECTED_TAXONOMY_NAMES & set(TOOL_REGISTRY))

    def test_raw_tools_still_registered(self):
        assert {"calculate", "reverse_string", "convert_length", "descriptive_stats"} <= set(
            TOOL_REGISTRY
        )

    def test_no_name_collisions_between_raw_and_group_tools(self):
        assert len(TOOL_REGISTRY) == len({t.name for t in TOOL_REGISTRY.values()})

    def test_resolve_ignores_unknown_names(self):
        tools = resolve_tools(["escalation_tools_agent", "not_a_tool"])
        assert [t.name for t in tools] == ["escalation_tools_agent"]

    def test_resolve_empty(self):
        assert resolve_tools(None) == []
        assert resolve_tools([]) == []


class TestGroupCoverage:
    def test_raw_tool_names_do_not_overlap_across_domains(self):
        seen: set[str] = set()
        for group, tools in RAW_TOOLS_BY_GROUP.items():
            names = {tool.name for tool in tools}
            assert not (names & seen), f"{group} overlaps with another group"
            seen |= names

    def test_every_raw_tool_is_in_the_registry(self):
        for tools in RAW_TOOLS_BY_GROUP.values():
            assert {tool.name for tool in tools} <= set(TOOL_REGISTRY)


class TestChatDefaultToolsAreGroupTools:
    def test_chat_gets_exactly_the_domain_group_tool_names(self):
        # escalation_tools_agent is bound unconditionally by ToolRouter now
        # (see tests/test_tool_router.py) — task_tools no longer lists it.
        settings = TutorSettings(_env_file=None)
        assert set(settings.tools_for(TaskType.CHAT)) == _EXPECTED_TAXONOMY_NAMES
