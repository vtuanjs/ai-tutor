"""Chemistry domain group agent: wraps this domain's raw tools behind one
sub-agent tool, `chemistry_tools_agent` (see `ai_tutor.tools.group_agent`)."""

from ai_tutor.tools.chemistry.tools import (
    dilution,
    ideal_gas_law,
    molarity,
    moles_from_mass,
    percent_yield,
    ph_from_concentration,
)
from ai_tutor.tools.group_agent import GroupToolName, ToolGroupAgent, make_group_tool

_AGENT = ToolGroupAgent(
    name="chemistry",
    tools=[
        molarity,
        moles_from_mass,
        ideal_gas_law,
        ph_from_concentration,
        dilution,
        percent_yield,
    ],
    system_prompt=(
        "You are a chemistry sub-agent. Never compute results yourself — "
        "always call your tools. Answer with just the result(s), concisely."
    ),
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
