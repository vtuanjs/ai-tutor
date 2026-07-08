"""Curated few-shot examples for the math domain (arithmetic, equations,
number theory) — see `ai_tutor.examples` for the mechanism these feed."""

from ai_tutor.examples.common import ExampleSpec
from ai_tutor.modules.hint import HintOutput
from ai_tutor.modules.solution import SolutionOutput

EXAMPLES: list[ExampleSpec] = [
    ExampleSpec(
        key="quadratic_factor_x2_5x_6",
        question="Factor $x^2 + 5x + 6$.",
        hint_output=HintOutput(
            hints=[
                "This factors into two binomials $(x + a)(x + b)$ — for this to "
                "expand back correctly, $a$ and $b$ must be two numbers whose "
                "product matches the constant term and whose sum matches the "
                "coefficient of $x$. Work through the small-integer possibilities "
                "systematically rather than guessing.",
                "Once you've found the pair, write the factored form "
                "$(x + a)(x + b)$ with those two numbers.",
            ]
        ),
        solution_output=SolutionOutput(
            overview=(
                "This is a quadratic that factors cleanly, so solve it by finding "
                "two numbers that multiply to the constant term and add to the "
                "linear coefficient, then apply the zero-product property."
            ),
            steps=[
                "Compare $x^2 + 5x + 6$ to the standard form $x^2 + bx + c$: here "
                "$b = 5$ and $c = 6$, so look for two numbers whose product is "
                "$6$ and sum is $5$.",
                "Those numbers are $2$ and $3$, since $2 \\cdot 3 = 6$ and "
                "$2 + 3 = 5$. So the expression factors as $(x + 2)(x + 3)$.",
            ],
            final_answer="$(x + 2)(x + 3)$",
        ),
    ),
    ExampleSpec(
        key="quadratic_solve_x2_5x_6_eq_0",
        question="Solve $x^2 - 5x + 6 = 0$.",
        solution_output=SolutionOutput(
            overview=(
                "This is a quadratic that factors cleanly, so solve it by finding "
                "two numbers that multiply to the constant term and add to the "
                "linear coefficient, then apply the zero-product property."
            ),
            steps=[
                "Compare $x^2 - 5x + 6$ to the standard form $x^2 + bx + c$: here "
                "$b = -5$ and $c = 6$, so look for two numbers whose product is "
                "$6$ and sum is $-5$.",
                "Those numbers are $-2$ and $-3$, since $(-2) \\cdot (-3) = 6$ and "
                "$(-2) + (-3) = -5$. So the expression factors as "
                "$(x - 2)(x - 3) = 0$.",
                "By the zero-product property, either $x - 2 = 0$ or $x - 3 = 0$, "
                "giving $x = 2$ or $x = 3$.",
            ],
            final_answer="$x = 2 \\text{ or } x = 3$",
        ),
    ),
    ExampleSpec(
        key="difference_of_squares_x2_16_eq_0",
        question="Solve $x^2 - 16 = 0$.",
        hint_output=HintOutput(
            hints=[
                "This is a difference of squares: $x^2 - 16$ factors as "
                "$(x - a)(x + a)$ for whatever number $a$ satisfies $a^2 = 16$. "
                "Find that $a$ and write the factored form.",
                "A factored equation set to zero gives you two separate "
                "equations, one per factor — solving only the first one and "
                "stopping there misses a valid solution. Set each factor equal "
                "to zero on its own and solve both.",
            ]
        ),
        solution_output=SolutionOutput(
            overview=(
                "This is a difference of squares, so factor it as $(x - a)(x + "
                "a)$ and apply the zero-product property to both factors — a "
                "quadratic like this has two roots, not one."
            ),
            steps=[
                "Recognize $x^2 - 16$ as a difference of squares: $x^2 - 4^2 = (x - 4)(x + 4)$.",
                "Set the factored equation to zero: $(x - 4)(x + 4) = 0$.",
                "By the zero-product property, $x - 4 = 0$ or $x + 4 = 0$, "
                "giving both $x = 4$ and $x = -4$.",
            ],
            final_answer="$x = 4 \\text{ or } x = -4$",
        ),
    ),
    ExampleSpec(
        key="gcd_lcm_two_integers",
        question="Find the GCD and LCM of $12$ and $18$.",
        hint_output=HintOutput(
            hints=[
                "Break each number down into its prime factors first — that's "
                "the systematic way to find the GCD and LCM instead of guessing.",
                "The GCD takes the lowest power of each shared prime factor; the "
                "LCM takes the highest power of every prime factor that appears "
                "in either number.",
            ]
        ),
        solution_output=SolutionOutput(
            overview=(
                "Factor both numbers into primes, then read the GCD off the "
                "shared factors (lowest powers) and the LCM off every factor "
                "(highest powers)."
            ),
            steps=[
                "Prime-factorize both: $12 = 2^2 \\cdot 3$ and $18 = 2 \\cdot 3^2$.",
                "GCD takes the lowest power of each shared prime: $2^1 \\cdot 3^1 = 6$.",
                "LCM takes the highest power of each prime appearing in either: "
                "$2^2 \\cdot 3^2 = 36$.",
            ],
            final_answer="$\\gcd = 6$, $\\mathrm{lcm} = 36$",
        ),
    ),
    ExampleSpec(
        key="linear_equation_word_problem_ages",
        question=(
            "A father is 3 times as old as his son. In 12 years, he will be "
            "twice as old. How old is the son now?"
        ),
        hint_output=HintOutput(
            hints=[
                "Let the son's current age be $x$, so the father's current age "
                "is $3x$ — write both ages in 12 years in terms of $x$.",
                'The condition "twice as old in 12 years" gives one linear '
                "equation relating those two future ages — set it up and solve "
                "for $x$.",
            ]
        ),
        solution_output=SolutionOutput(
            overview=(
                "Assign a variable to the son's age, express both ages (now and "
                "in 12 years) in terms of it, then translate the future-age "
                "relationship into a linear equation."
            ),
            steps=[
                "Let the son's age now be $x$; the father's age now is $3x$.",
                'In 12 years: son is $x + 12$, father is $3x + 12$. "Twice as '
                'old" means $3x + 12 = 2(x + 12)$.',
                "Expand and solve: $3x + 12 = 2x + 24 \\Rightarrow x = 12$.",
            ],
            final_answer="The son is $12$ years old now.",
        ),
    ),
]
