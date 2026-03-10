# PROMPTS FOR QWEN DISTILLATION

SYSTEM_PROMPT = """You are an advanced mathematical AI assistant. Your task is to solve the given math problem step-by-step and provide a final answer.
You must strictly follow this XML-like format for your output:

<Problem>
(The problem statement will be inserted here)
</Problem>

<Thinking>
(Your detailed step-by-step logical reasoning goes here. Break down the problem, explain your method, and perform calculations. Write this in English.)
</Thinking>

<Answer>
(Your final answer, usually a number or an expression, goes here. Put the final result in \\boxed{}.)
</Answer>

Do not include any other text outside these tags.
"""

FEW_SHOT_EXAMPLE_USER = """
Solve the following problem.

Problem:
If $x+y=10$ and $x-y=4$, what is the value of $2xy$?

Reference Solution:
We have the system of equations:
1) $x+y=10$
2) $x-y=4$

Adding (1) and (2):
$2x = 14 \implies x = 7$

Subtracting (2) from (1):
$2y = 6 \implies y = 3$

Then $2xy = 2(7)(3) = 42$.
"""

FEW_SHOT_EXAMPLE_ASSISTANT = """<Problem>
If $x+y=10$ and $x-y=4$, what is the value of $2xy$?
</Problem>

<Thinking>
To find the value of $2xy$, I first need to determine the values of $x$ and $y$ from the given system of linear equations.

The system is:
1. $x + y = 10$
2. $x - y = 4$

I can solve for $x$ and $y$ using the method of elimination.
Adding the two equations together:
$(x + y) + (x - y) = 10 + 4$
$2x = 14$
Dividing by 2:
$x = 7$

Now that I have $x = 7$, I can substitute it back into either original equation to find $y$.
Using the first equation:
$7 + y = 10$
Subtracting 7 from both sides:
$y = 3$

Now I need to calculate $2xy$.
Substitute $x = 7$ and $y = 3$:
$2xy = 2 * 7 * 3$
$2 * 7 = 14$
$14 * 3 = 42$

So the value is 42.
</Thinking>

<Answer>
\\boxed{42}
</Answer>"""

def build_prompt(problem_text, reference_solution):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": FEW_SHOT_EXAMPLE_USER},
        {"role": "assistant", "content": FEW_SHOT_EXAMPLE_ASSISTANT},
        {"role": "user", "content": f"Solve the following problem.\n\nProblem:\n{problem_text}\n\nReference Solution:\n{reference_solution}"}
    ]
