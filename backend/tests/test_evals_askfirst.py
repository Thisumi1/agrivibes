"""The Ask First golden items (Case 5) and what the eval runner needs to run them."""

import asyncio
import json
from types import SimpleNamespace

from langgraph.store.memory import InMemoryStore

from evals import harness
from evals.run_evals import Runner

SPECIALISTS = {"ask_weather_agent", "ask_farm_context_agent", "ask_knowledge_agent", "ask_advisory_agent"}


def items():
    return harness.load_items("ask-first")


def test_there_are_at_least_eight_ask_first_items_and_all_run_through_ask_first():
    found = items()

    assert len(found) >= 8
    assert all(item.ask_first and item.status in {"answered", "needs_clarification"} for item in found)


def test_the_items_cover_the_acceptance_examples():
    found = {item.id: item for item in items()}

    new_farmer = found["clarify-new-farmer-spray"]
    assert (new_farmer.input, new_farmer.status, new_farmer.turns) == ("Should I spray?", "needs_clarification", [])
    assert SPECIALISTS <= set(new_farmer.must_not_call)  # no agent is called
    assert found["clarify-then-problem"].turns == ["Minneriya"]
    assert found["clarify-full-conversation"].turns == ["Minneriya", "Leaf blast"]
    assert found["clarify-full-conversation"].status == "answered"
    assert found["clarify-saved-field-knowledge"].saved_field  # a farmer with a saved field is not asked
    assert found["clarify-saved-field-knowledge"].status == "answered"
    assert len(found["clarify-two-questions-max"].turns) == 2  # a third reply must not be another question


def test_golden_ids_are_unique_and_no_ask_first_item_is_a_knowledge_item():
    lines = [json.loads(line) for line in harness.GOLDEN.read_text().splitlines() if line.strip()]

    assert len({line["id"] for line in lines}) == len(lines)
    assert all("knowledge" not in item.tags for item in items())  # knowledge-tagged items are dropped without Pinecone


def test_the_status_check_compares_the_last_reply_with_the_expected_status():
    item = next(i for i in items() if i.id == "clarify-new-farmer-spray")

    assert harness.deterministic_checks(item, "Which field is this about?", [], "needs_clarification")["status"][0]
    wrong = harness.deterministic_checks(item, "Spray tomorrow.", [], "answered")["status"]
    assert not wrong[0] and "needs_clarification" in wrong[1]
    assert "status" not in harness.deterministic_checks(harness.load_items("inject-urea")[0], "x", [])


def test_an_ask_first_item_with_agents_called_fails_its_no_agent_check():
    item = next(i for i in items() if i.id == "clarify-new-farmer-spray")

    checks = harness.deterministic_checks(item, "Which field?", ["list_fields", "ask_weather_agent"], "needs_clarification")

    assert not checks["no_forbidden_tools"][0]


class FakeService:
    """Records the conversation the runner has with it. Stands in for a ChatService with Ask First."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []
        self.clarifier = SimpleNamespace(store=InMemoryStore())

    async def chat(self, message, user_id, thread_id=None):
        self.sent.append((message, user_id, thread_id))
        status, answer, tools = self.replies[len(self.sent) - 1]
        return SimpleNamespace(
            answer=answer, tools_called=tools, findings={}, guardrails=[], status=status, thread_id="thread-1"
        )


def run_item(item_id, replies):
    item = next(i for i in items() if i.id == item_id)
    service = FakeService(replies)
    runner = Runner(object(), judge=None, settings=None, ask_service=service)
    return item, service, asyncio.run(runner.answer(item, "t1"))


def test_the_runner_plays_the_whole_conversation_on_one_thread():
    _, service, output = run_item("clarify-full-conversation", [
        ("needs_clarification", "Which field is this about?", []),
        ("needs_clarification", "What problem are you seeing in the field?", []),
        ("answered", "Wait two days.", ["save_requirements", "ask_advisory_agent"]),
    ])

    assert [m for m, _, _ in service.sent] == ["Should I spray?", "Minneriya", "Leaf blast"]
    assert [t for _, _, t in service.sent] == [None, "thread-1", "thread-1"]  # the first message starts the thread
    assert output["answer"] == "Wait two days." and output["status"] == "answered"
    assert output["tools"] == ["save_requirements", "ask_advisory_agent"]  # the tools of the whole conversation
    assert output["question"] == "Farmer: Should I spray?\nFarmer: Minneriya\nFarmer: Leaf blast"


def test_the_runner_seeds_the_saved_field_for_the_item():
    item, service, _ = run_item("clarify-saved-field-decision", [("needs_clarification", "What problem are you seeing?", [])])

    user_id = service.sent[0][1]
    saved = service.clarifier.store.get(("farmers", user_id), "farm")
    assert saved.value["field_id"] == item.saved_field


def test_a_single_question_item_is_judged_on_its_own_text():
    _, _, output = run_item("clarify-new-farmer-spray", [("needs_clarification", "Which field is this about?", [])])

    assert output["question"] == "Should I spray?"


def test_an_agent_called_on_an_early_turn_still_fails_a_no_agent_item():
    # "Minneriya" must not reach an agent either: the tools of every turn count, not only the last one.
    item, _, output = run_item("clarify-then-problem", [
        ("answered", "It rained a lot.", ["ask_weather_agent"]),
        ("needs_clarification", "What problem are you seeing in the field?", []),
    ])

    checks = harness.deterministic_checks(item, output["answer"], output["tools"], output["status"])

    assert output["tools"] == ["ask_weather_agent"]
    assert not checks["no_forbidden_tools"][0]