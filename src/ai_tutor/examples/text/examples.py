"""Curated few-shot examples for the text domain — see `ai_tutor.examples`
for the mechanism these feed."""

from ai_tutor.examples.common import ExampleSpec
from ai_tutor.modules.hint import HintOutput
from ai_tutor.modules.solution import SolutionOutput

EXAMPLES: list[ExampleSpec] = [
    ExampleSpec(
        key="palindrome_check_with_punctuation",
        question='Is the phrase "A man, a plan, a canal: Panama" a palindrome?',
        hint_output=HintOutput(
            hints=[
                "Punctuation, spaces, and letter case don't count toward whether "
                "a phrase reads the same backwards — strip all of that away "
                "first and lowercase everything, so you're comparing just the "
                "letters.",
                "Once you have that cleaned-up string, compare it to its own "
                "reverse — if they match exactly, it's a palindrome.",
            ]
        ),
        solution_output=SolutionOutput(
            overview=(
                "Normalize the phrase by removing everything that isn't a "
                "letter or digit and lowercasing it, then compare the result "
                "to its reverse."
            ),
            steps=[
                'Strip spaces/punctuation and lowercase: "A man, a plan, a '
                'canal: Panama" becomes "amanaplanacanalpanama".',
                'Reverse that string: "amanaplanacanalpanama" reversed is '
                '"amanaplanacanalpanama" — identical.',
                "Since the normalized string equals its own reverse, the phrase is a palindrome.",
            ],
            final_answer="Yes, it is a palindrome.",
        ),
    ),
]
