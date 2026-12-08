"""Pin every prompt to the exact text it had before the prompts moved into files."""

import hashlib
from importlib import resources

from multirag_eval import model_calls, prompts
from multirag_eval.corpus.rendering import render_context_message
from multirag_eval.evaluation.judging import read_judge_brief

ANSWER_SYSTEM_PROMPT = (
    "You are a financial analyst answering questions about company filings "
    "(10-K, 10-Q, 8-K and earnings releases). "
    "Use only the context provided in this conversation; do not use outside knowledge. "
    "Give the direct answer first, in one to three sentences, with its unit and the period it refers to. "  # noqa: E501
    "When the answer needs a calculation, show the inputs and the result in one short line. "
    "If the context does not contain the information needed to answer, reply exactly: "
    "Cannot be answered from the provided context."
)
EXCERPTS_PREAMBLE = "The following are excerpts from company filings."
WARM_UP_QUESTION = "Reply with the single word READY."
RELEVANCE_INSTRUCTION = (
    'Does this passage contain information needed to answer the question: "{question}"?'
)
FULL_CONTEXT_PREAMBLE = "The following are {n} company filings."
QUESTION_MESSAGE = "Question: {question}"
JUDGE_BRIEF_BYTES = 1924
JUDGE_BRIEF_SHA256 = "2c426ee55edb6912b6cb204efacde339df3b32e52d81c6958dd7f8f6beea356e"


def test_the_answer_prompts_keep_their_text() -> None:
    """The SubQ system prompt and the fixed messages are unchanged, byte for byte."""
    assert model_calls.ANSWER_SYSTEM_PROMPT == ANSWER_SYSTEM_PROMPT
    assert model_calls.EXCERPTS_PREAMBLE == EXCERPTS_PREAMBLE
    assert model_calls.WARM_UP_QUESTION == WARM_UP_QUESTION


def test_the_relevance_instruction_keeps_its_placeholder() -> None:
    """The Decisions instruction is unchanged and still quotes the question."""
    assert model_calls.RELEVANCE_INSTRUCTION == RELEVANCE_INSTRUCTION
    assert model_calls.RELEVANCE_INSTRUCTION.format(question='a {b} "c"') == (
        'Does this passage contain information needed to answer the question: "a {b} "c""?'
    )


def test_the_question_message_wraps_the_question() -> None:
    """The question message is `Question: ` and the question, braces left alone."""
    assert model_calls.build_question_message("What was {x}?") == "Question: What was {x}?"


def test_the_full_context_preamble_counts_the_filings() -> None:
    """The context message opens with the filing count line."""
    assert render_context_message(["<f/>"] * 3).startswith(
        "The following are 3 company filings.\n\n<f/>"
    )


def test_the_judge_brief_keeps_its_bytes() -> None:
    """The judge brief is unchanged, its final newline included."""
    brief = read_judge_brief().encode("utf-8")
    assert len(brief) == JUDGE_BRIEF_BYTES
    assert hashlib.sha256(brief).hexdigest() == JUDGE_BRIEF_SHA256


def test_every_prompt_file_loads_byte_identical() -> None:
    """Each shipped prompt file loads to exactly its pinned text, with no file left unpinned."""
    pinned = {
        "answer_system": ANSWER_SYSTEM_PROMPT,
        "excerpts_preamble": EXCERPTS_PREAMBLE,
        "warm_up_question": WARM_UP_QUESTION,
        "relevance_instruction": RELEVANCE_INSTRUCTION,
        "full_context_preamble": FULL_CONTEXT_PREAMBLE,
        "question_message": QUESTION_MESSAGE,
    }
    for name, text in pinned.items():
        assert prompts.load(name).encode("utf-8") == text.encode("utf-8"), name
    brief = prompts.load("judge_brief").encode("utf-8")
    assert hashlib.sha256(brief).hexdigest() == JUDGE_BRIEF_SHA256
    shipped = {
        entry.name.removesuffix(".txt")
        for entry in resources.files(prompts).iterdir()
        if entry.name.endswith(".txt")
    }
    assert shipped == {*pinned, "judge_brief"}
