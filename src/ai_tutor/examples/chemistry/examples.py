"""Curated few-shot examples for the chemistry domain — see
`ai_tutor.examples` for the mechanism these feed."""

from ai_tutor.examples.common import ExampleSpec
from ai_tutor.modules.hint import HintOutput
from ai_tutor.modules.solution import SolutionOutput

EXAMPLES: list[ExampleSpec] = [
    ExampleSpec(
        key="molarity_from_moles_and_volume",
        question=(
            "What is the molarity of a solution containing $0.5$ moles of "
            "NaCl dissolved in $2$ liters of water?"
        ),
        hint_output=HintOutput(
            hints=[
                "Molarity relates moles of solute to the volume of solution "
                "it's dissolved in — write down that relationship before "
                "plugging in numbers.",
                "Divide the given moles by the given volume in liters.",
            ]
        ),
        solution_output=SolutionOutput(
            overview="Molarity is moles of solute divided by liters of solution.",
            steps=[
                "$M = \\dfrac{\\text{moles}}{\\text{liters}} = \\dfrac{0.5}{2}$.",
                "$0.5 / 2 = 0.25$.",
            ],
            final_answer="$0.25\\,\\text{M}$",
        ),
    ),
    ExampleSpec(
        key="ph_from_hydrogen_ion_concentration",
        question=(
            "What is the pH of a solution with a hydrogen ion concentration "
            "of $1 \\times 10^{-4}\\,\\text{mol/L}$?"
        ),
        solution_output=SolutionOutput(
            overview="pH is the negative base-10 logarithm of the hydrogen ion concentration.",
            steps=[
                "$\\text{pH} = -\\log_{10}[\\text{H}^+] = -\\log_{10}(1 \\times 10^{-4})$.",
                "$-\\log_{10}(10^{-4}) = 4$.",
            ],
            final_answer="$\\text{pH} = 4$",
        ),
    ),
]
