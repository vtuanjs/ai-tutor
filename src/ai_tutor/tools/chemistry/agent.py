"""Chemistry domain group agent: wraps this domain's raw tools behind one
sub-agent tool, `chemistry_tools_agent` (see `ai_tutor.tools.group_agent`)."""

from ai_tutor.tools.chemistry.tools import RAW_TOOLS
from ai_tutor.tools.group_agent import (
    GroupToolName,
    ToolGroupAgent,
    group_system_prompt,
    make_group_tool,
)

_AGENT = ToolGroupAgent(
    name="chemistry",
    tools=RAW_TOOLS,
    system_prompt=group_system_prompt("chemistry"),
)

chemistry_tools_agent = make_group_tool(
    GroupToolName.CHEMISTRY,
    "Delegate an introductory chemistry question (molarity, moles from "
    "mass, the ideal gas law, pH from hydrogen ion concentration, "
    "dilutions, percent yield) to the chemistry tool group. Use this "
    "instead of doing the formula arithmetic yourself. Example: "
    'chemistry_tools_agent("what is the molarity of 2 moles of solute in 4 '
    'liters of solution?") -> "0.5 mol/L."',
    _AGENT,
)
