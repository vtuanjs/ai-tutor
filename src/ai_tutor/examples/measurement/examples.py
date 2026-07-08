"""Curated few-shot examples for the measurement domain (unit conversion and
geometry) — see `ai_tutor.examples` for the mechanism these feed."""

from ai_tutor.examples.common import ExampleSpec
from ai_tutor.modules.hint import HintOutput
from ai_tutor.modules.solution import SolutionOutput

EXAMPLES: list[ExampleSpec] = [
    ExampleSpec(
        key="circle_area_and_circumference",
        question=(
            "A circle has radius $7\\,\\text{cm}$. What are its area and "
            "circumference? (use $\\pi \\approx 3.14159$)"
        ),
        hint_output=HintOutput(
            hints=[
                "Area and circumference each come from a formula in terms of "
                "the radius — area is $\\pi r^2$, circumference is $2\\pi r$. "
                "Write down both formulas before substituting anything.",
                "Substitute $r = 7$ into each formula separately and simplify "
                "$r^2$ first for the area before multiplying by $\\pi$.",
            ]
        ),
        solution_output=SolutionOutput(
            overview=(
                "Apply the standard circle formulas, area $= \\pi r^2$ and "
                "circumference $= 2\\pi r$, substituting the given radius into "
                "each."
            ),
            steps=[
                "Area: $\\pi r^2 = 3.14159 \\times 7^2 = 3.14159 \\times 49 "
                "\\approx 153.94\\,\\text{cm}^2$.",
                "Circumference: $2\\pi r = 2 \\times 3.14159 \\times 7 "
                "\\approx 43.98\\,\\text{cm}$.",
            ],
            final_answer=(
                "Area $\\approx 153.94\\,\\text{cm}^2$, circumference $\\approx 43.98\\,\\text{cm}$"
            ),
        ),
    ),
    ExampleSpec(
        key="convert_km_to_miles",
        question="Convert $10\\,\\text{km}$ to miles.",
        solution_output=SolutionOutput(
            overview=("Multiply by the fixed conversion factor between kilometers and miles."),
            steps=[
                "$1\\,\\text{km} \\approx 0.621371\\,\\text{miles}$.",
                "$10 \\times 0.621371 \\approx 6.21\\,\\text{miles}$.",
            ],
            final_answer="$\\approx 6.21\\,\\text{miles}$",
        ),
    ),
]
