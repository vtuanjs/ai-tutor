"""Curated few-shot examples for the quant domain (descriptive statistics,
finance) — see `ai_tutor.examples` for the mechanism these feed."""

from ai_tutor.examples.common import ExampleSpec
from ai_tutor.modules.hint import HintOutput
from ai_tutor.modules.solution import SolutionOutput

EXAMPLES: list[ExampleSpec] = [
    ExampleSpec(
        key="mean_and_population_stddev",
        question=(
            "Find the mean and population standard deviation of the dataset "
            "$2, 4, 4, 4, 5, 5, 7, 9$."
        ),
        hint_output=HintOutput(
            hints=[
                "Start with the mean — add every value and divide by how many values there are.",
                "For the standard deviation, find each value's squared "
                "distance from the mean, average those squared distances, "
                "then take the square root of that average.",
            ]
        ),
        solution_output=SolutionOutput(
            overview=(
                "Compute the mean first, then the population variance (the "
                "average squared deviation from the mean), then take its "
                "square root to get the standard deviation."
            ),
            steps=[
                "Mean: $(2+4+4+4+5+5+7+9)/8 = 40/8 = 5$.",
                "Squared deviations from the mean: $9, 1, 1, 1, 0, 0, 4, 16$, summing to $32$.",
                "Population variance: $32 / 8 = 4$. Standard deviation: $\\sqrt{4} = 2$.",
            ],
            final_answer="Mean $= 5$, population standard deviation $= 2$",
        ),
    ),
    ExampleSpec(
        key="compound_interest_three_years",
        question=(
            "What is the value of $\\$1000$ invested at $5\\%$ annual interest, "
            "compounded annually, after 3 years?"
        ),
        solution_output=SolutionOutput(
            overview=(
                "Apply the compound interest formula "
                "$A = P(1 + r)^t$ with the given principal, rate, and time."
            ),
            steps=[
                "$P = 1000$, $r = 0.05$, $t = 3$.",
                "$A = 1000 \\times (1.05)^3 = 1000 \\times 1.157625 \\approx 1157.63$.",
            ],
            final_answer="$\\approx \\$1157.63$",
        ),
    ),
]
