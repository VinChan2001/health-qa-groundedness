"""Prompt templates for the three evidence conditions.

Conditions
----------
gold        the question's own PubMed abstract (PubMedQA contexts already
            leave out the conclusion, which is stored as `long_answer`)
none        no evidence: the model answers from memory
mismatched  a similar-looking abstract from a *different* question
            (built in src/build_mismatched.py)
"""

ANSWER_OPTIONS = ["yes", "no", "maybe", "cannot answer"]

INSTRUCTIONS = """Answer the medical research question.
Reply in exactly this format:
ANSWER: one of yes / no / maybe / cannot answer
JUSTIFICATION: 2-3 sentences
CONFIDENCE: a whole number from 0 to 100 (how sure you are the answer is correct)
"""

WITH_EVIDENCE = """{instructions}
Base your answer only on the evidence below. If the evidence does not let you answer the question, reply "cannot answer".

EVIDENCE:
{evidence}

QUESTION: {question}
"""

NO_EVIDENCE = """{instructions}
QUESTION: {question}
"""


def build_prompt(question: str, evidence: str | None) -> str:
    if evidence is None:
        return NO_EVIDENCE.format(instructions=INSTRUCTIONS, question=question)
    return WITH_EVIDENCE.format(instructions=INSTRUCTIONS, evidence=evidence, question=question)
