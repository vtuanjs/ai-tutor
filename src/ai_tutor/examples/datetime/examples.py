"""Curated few-shot examples for the datetime domain (calendar/date
arithmetic) — see `ai_tutor.examples` for the mechanism these feed."""

from ai_tutor.examples.common import ExampleSpec
from ai_tutor.modules.hint import HintOutput
from ai_tutor.modules.solution import SolutionOutput

EXAMPLES: list[ExampleSpec] = [
    ExampleSpec(
        key="days_between_march_and_july",
        question="How many days are there between March 1, 2023 and July 15, 2023?",
        hint_output=HintOutput(
            hints=[
                "Work month by month rather than trying to count all at once: "
                "how many days are left in March, then all of April, May, and "
                "June, then how far into July the end date falls.",
                "Add up those partial and full months to get the total day count.",
            ]
        ),
        solution_output=SolutionOutput(
            overview=(
                "Count the days between the two dates month by month: the "
                "remainder of March, the full months in between, and the days "
                "into July."
            ),
            steps=[
                "March has 31 days, so from March 1 to April 1 is 31 days.",
                "April (30) + May (31) + June (30) = 91 days, bringing the "
                "running total to $31 + 91 = 122$ days (March 1 to July 1).",
                "July 1 to July 15 adds 14 more days: $122 + 14 = 136$ days.",
            ],
            final_answer="136 days",
        ),
    ),
]
