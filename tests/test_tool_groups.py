"""Tests wiring the tool registry and the default (now-empty) task_tools
config — there is no per-task domain allowlist anymore, see
ai_tutor.tools.router's module docstring."""

from ai_tutor.settings import TutorSettings
from ai_tutor.task_type import TaskType
from ai_tutor.tools import GROUP_TOOLS, RAW_TOOLS_BY_GROUP, TOOL_REGISTRY, resolve_tools

_EXPECTED_TAXONOMY_NAMES = {
    "math_tools_agent",
    "text_tools_agent",
    "measurement_tools_agent",
    "quant_tools_agent",
    "datetime_tools_agent",
    "physics_tools_agent",
    "chemistry_tools_agent",
}


class TestGroupTools:
    def test_only_escalation_is_a_real_group_tool(self):
        # Every other domain's "group tool name" was a taxonomy label only,
        # and is gone entirely now (see ai_tutor.tool_names.GroupToolName).
        assert {t.name for t in GROUP_TOOLS} == {"escalation_tools_agent"}

    def test_group_tools_take_a_single_query_argument(self):
        for group_tool in GROUP_TOOLS:
            assert set(group_tool.args) == {"query"}

    def test_every_group_tool_has_a_selection_docstring(self):
        for group_tool in GROUP_TOOLS:
            assert group_tool.description
            assert "Example:" in group_tool.description


class TestRegistryContainsRawAndGroupTools:
    def test_escalation_group_tool_registered(self):
        assert "escalation_tools_agent" in TOOL_REGISTRY

    def test_taxonomy_only_names_are_not_registered(self):
        # A former taxonomy label (e.g. "math_tools_agent") never resolves
        # to a bindable tool — only its domain's raw tools do.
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


class TestTaskToolsDefaultsToEmpty:
    def test_chat_has_no_raw_tool_name_override_by_default(self):
        # No per-task domain allowlist anymore: task_tools defaults to
        # empty, meaning "always full-catalog 2-layer routing" — see
        # ai_tutor.tools.router's module docstring.
        settings = TutorSettings(_env_file=None)
        assert settings.tools_for(TaskType.CHAT) == []
        assert settings.tools_for(TaskType.HINT) == []
        assert settings.tools_for(TaskType.SOLUTION) == []
