"""Ask First: decide, before any specialist runs, whether the farmer has said enough.

A decision such as "Should I spray?" cannot be answered without a field and a problem. Running
every agent on almost nothing wastes tokens and invites a guess, so the Clarifier asks one short
question instead. The model only reads the message (see `Triage`). The rules about what each
kind of question needs, and the question the farmer is asked, are plain code.
"""

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from agrivibe.core.guardrails import redact_pii

logger = logging.getLogger(__name__)

# What each kind of question needs before a specialist can work on it, in the order we ask.
NEEDS: dict[str, tuple[str, ...]] = {
    "knowledge": (),  # a general question about growing paddy, rates or rules needs nothing
    "field_state": ("field",),  # how a field is doing needs to know which field
    "decision": ("field", "problem"),  # whether to act needs the field and what the farmer is dealing with
    "other": (),  # greetings and thanks
}
QUESTIONS = {"field": "Which field is this about?", "problem": "What problem are you seeing in the field?"}
MAX_QUESTIONS = 2  # never more than two questions in a row
# What the farmer is told, with no agent run, when they have been asked twice and still have not said everything.
# It is a statement and not a third question, and it never depends on what a model decides to say.
GAVE_UP = (
    "I still do not know your {things}, so I cannot give you a safe answer. "
    "When you know, send your question again with those details and I will check the weather and satellite for you."
)
# Added to a general question. The orchestrator's own prompt wants to know the field before it calls a specialist,
# so without this it asks "which field?" about a question that needs no field.
KNOWLEDGE_NOTE = "[A general question: do not look up or ask about the farmer's fields. Call ask_knowledge_agent only.]"

TRIAGE_PROMPT = """You read one message from a farmer to AgriVibe, a farm assistant for Sri Lanka. \
You do not answer the farmer. You only report three things.

question_type:
- knowledge: a general question about growing paddy, rates, schedules or rules, for example \
"What is the urea rate for Bg 352?" or "When do subsidy claims close?".
- field_state: how the farmer's own field is doing now, for example "Is my field stressed?".
- decision: whether to do something on the farmer's field, such as spray, fertilise or irrigate, \
for example "Should I spray?" or "Can I fertilise this week?".
- other: a greeting, thanks, or anything else.

field: the field the farmer named, in their words: an ID such as SL-PADDY-MINNERIYA or a name such \
as Minneriya. null if they named none. "my field" is not a name.

problem: what the farmer is dealing with or wants to achieve: a symptom, pest, disease or goal, for \
example leaf blast, yellow leaves, low yield or fertiliser timing. null when they name only an \
action, such as "Should I spray?".

If the message says the farmer was just asked for their field or their problem, a short reply is \
the answer to that question: "Minneriya" is a field, "leaf blast" is a problem.
Never invent a field or a problem the farmer did not write."""


class Triage(BaseModel):
    """What the model reads out of one message."""

    question_type: Literal["knowledge", "field_state", "decision", "other"]
    field: str | None = Field(description="The field the farmer named, in their words, or null if they named none.")
    problem: str | None = Field(description="What the farmer is dealing with or wants, or null if they named none.")


# (message, what the farmer was just asked for, run config) -> Triage
Triager = Callable[[str, str | None, RunnableConfig | None], Awaitable[Triage]]


def build_triager(model: BaseChatModel) -> Triager:
    """Builds the function that reads a message with the chat model.

    Args:
        model: The chat model. It answers with a `Triage` and nothing else.

    Returns:
        An async function: message, what the farmer was just asked for (or None), run config.
    """
    structured = model.with_structured_output(Triage)

    async def triage(message: str, asking: str | None, config: RunnableConfig | None = None) -> Triage:
        hint = f"(The farmer was just asked for their {asking}.)\n" if asking else ""
        return await structured.ainvoke([("system", TRIAGE_PROMPT), ("human", f"{hint}Farmer: {message}")], config)

    return triage


def missing(question_type: str, field: str | None, problem: str | None) -> list[str]:
    """Lists what a question still needs, in the order we ask for it.

    Args:
        question_type: One of NEEDS.
        field: The field known so far, or None.
        problem: The problem known so far, or None.

    Returns:
        "field" and/or "problem". Empty when the question can go to the agents.
    """
    known = {"field": field, "problem": problem}
    return [need for need in NEEDS[question_type] if not known[need]]


def compose(question: str, field: str | None, problem: str | None) -> str:
    """Puts the farmer's answers back next to their first question, for the orchestrator to read.

    Args:
        question: The farmer's first question.
        field: The field they gave, or None.
        problem: The problem they gave, or None.
    """
    details = [f"{label}: {value}" for label, value in (("field", field), ("problem", problem)) if value]
    return f"{question} ({'; '.join(details)})" if details else question


@dataclass
class Review:
    """The Clarifier's verdict on one message."""

    question: str | None  # set: ask the farmer this, run no agent
    message: str  # when there is no question and no reply: what the orchestrator should receive
    reply: str | None = None  # set: answer the farmer with this, run no agent (we gave up asking)


class Clarifier:
    """Asks the farmer for what is missing, one short question at a time, before any agent runs.

    Keeps a small record per conversation in the store, under ("clarify", user_id, thread_id):
    the first question, what the farmer has told us, and how many questions we have asked.
    """

    def __init__(self, triage: Triager, store: BaseStore, max_questions: int = MAX_QUESTIONS):
        """Initializes the Clarifier.

        Args:
            triage: Reads a message. Built by `build_triager`; tests pass a scripted one.
            store: The store the orchestrator uses. It holds the farmer's saved field and, here,
                the questions in progress.
            max_questions: How many questions in a row we ask before we stop asking and say what is missing.
        """
        self.triage = triage
        self.store = store
        self.max_questions = max_questions

    async def review(
        self, message: str, user_id: str, thread_id: str, config: RunnableConfig | None = None
    ) -> Review:
        """Decides whether to ask a question, to say what is missing, or to let the message through.

        Args:
            message: What the farmer wrote.
            user_id: Who wrote it. A saved field for this farmer means we never ask about the field.
            thread_id: The conversation. A reply on a thread with a question in progress answers it.
            config: The run config, so the reading of the message is traced with the turn.

        Returns:
            A question to ask, a reply that says what is missing, or the message for the orchestrator.
            If anything goes wrong reading the message, the message goes through unchanged: asking is a
            convenience, not a gate.
        """
        namespace = ("clarify", user_id, thread_id)
        pending = await self.store.aget(namespace, "pending")
        record = pending.value if pending else None
        safe = redact_pii(message)  # the model that reads the message never sees a NIC or phone number
        try:
            read = await self.triage(safe, record["asking"] if record else None, config)
        except Exception:  # a failed reading must not stop the farmer from getting an answer
            logger.warning("clarify: could not read the message, sending it on", exc_info=True)
            return Review(None, message)

        if record:
            question, question_type = record["question"], record["question_type"]
            field, problem = read.field or record["field"], read.problem or record["problem"]
            asked = record["asked"]
        else:
            question, question_type = safe, read.question_type
            field, problem, asked = read.field, read.problem, 0

        saved = await self.store.aget(("farmers", user_id), "farm")
        needs = missing(question_type, field or (saved.value["field_id"] if saved else None), problem)
        if needs and asked < self.max_questions:
            await self.store.aput(namespace, "pending", {
                "question": question, "question_type": question_type, "field": field, "problem": problem,
                "asked": asked + 1, "asking": needs[0],
            })
            return Review(QUESTIONS[needs[0]], message)

        if record:
            await self.store.adelete(namespace, "pending")
            if needs:  # asked twice and still missing: no third question, and no guessing either
                return Review(None, message, GAVE_UP.format(things=" and ".join(needs)))
            return Review(None, compose(question, field, problem))
        if question_type == "knowledge":
            return Review(None, f"{message} {KNOWLEDGE_NOTE}")
        return Review(None, message)