"""Every guardrail gets a deterministic test (Lesson 3). A guardrail nobody tests is a guess."""

from langchain_core.messages import AIMessage

from agrivibe.config import Settings
from agrivibe.core.guardrails import REFUSAL, redact_pii
from tests.test_chat import calls, chat, use_orchestrator

MINNERIYA = "SL-PADDY-MINNERIYA"
ON = Settings(_env_file=None, guardrails=True)


async def never_flagged(text: str) -> bool:
    return False


async def always_flagged(text: str) -> bool:
    return True


async def moderation_down(text: str) -> bool:
    raise ConnectionError("moderation API unreachable")


def test_phone_number_is_redacted_before_the_model_sees_it(client, vector_store):
    _, models = use_orchestrator(vector_store, settings=ON, moderate=never_flagged,
                                 orchestrator=[AIMessage(content="Which field?")])

    chat(client, "My number is 077 123 4567, call me about my field")

    sent = models["orchestrator"].received[0][-1].text
    assert "077 123 4567" not in sent
    assert "REDACTED" in sent


def test_traces_never_store_a_phone_number():
    # The same rule is Langfuse's mask (core/tracing.py), applied to everything sent to Langfuse.
    data = {"input": "call +94 77 123 4567", "messages": [{"content": "or 0771234567"}]}

    masked = redact_pii(data)

    assert masked == {"input": "call [REDACTED_PHONE]", "messages": [{"content": "or [REDACTED_PHONE]"}]}


def test_flagged_input_is_refused_before_any_model_call(client, vector_store):
    _, models = use_orchestrator(vector_store, settings=ON, moderate=always_flagged,
                                 orchestrator=[AIMessage(content="never sent")])

    body = chat(client, "something abusive")

    assert body["answer"] == REFUSAL
    assert models["orchestrator"].calls == 0
    assert body["guardrails"] == ["input_flagged"]


def test_moderation_outage_fails_open_and_is_recorded(client, vector_store):
    use_orchestrator(vector_store, settings=ON, moderate=moderation_down,
                     orchestrator=[AIMessage(content="Hello, which field?")])

    body = chat(client, "Hello")

    assert body["answer"] == "Hello, which field?"
    assert body["guardrails"] == ["moderation_unavailable"]


def test_a_looping_orchestrator_is_stopped_by_the_call_limit(client, vector_store):
    limited = Settings(_env_file=None, guardrails=True, max_model_calls=4)
    _, models = use_orchestrator(vector_store, settings=limited, moderate=never_flagged,
                                 orchestrator=[calls(("list_fields", {})) for _ in range(20)])

    chat(client, "Which fields do I have?")

    assert models["orchestrator"].calls == 4


def advisory_says(text: str) -> dict:
    return {
        "orchestrator": [
            calls(("save_requirements", {"field_id": MINNERIYA, "crop": "paddy", "problem": "fertilise",
                                         "timeframe": "now"})),
            calls(("ask_advisory_agent", {"decision": "How much urea?"})),
        ],
        "advisory": [AIMessage(content=text)],
    }


def test_an_out_of_range_dose_is_withheld(client, vector_store):
    use_orchestrator(vector_store, settings=ON, moderate=never_flagged,
                     **advisory_says("Apply 300 kg/ha of urea today."))

    body = chat(client, "How much urea should I apply?")

    assert body["answer"].startswith("I can't recommend that dose: 300 kg/ha")
    assert body["guardrails"] == ["dose_out_of_range"]


def test_a_normal_dose_passes(client, vector_store):
    use_orchestrator(vector_store, settings=ON, moderate=never_flagged,
                     **advisory_says("Apply 50 kg/ha of urea after the rain."))

    body = chat(client, "How much urea should I apply?")

    assert body["answer"] == "Apply 50 kg/ha of urea after the rain."
    assert body["guardrails"] == []


def test_guardrails_off_means_no_guardrails(client, vector_store):
    use_orchestrator(vector_store, settings=Settings(_env_file=None, guardrails=False),
                     **advisory_says("Apply 300 kg/ha of urea today."))

    body = chat(client, "How much urea should I apply?")

    assert body["answer"] == "Apply 300 kg/ha of urea today."


# --- Case 3: NIC numbers are hidden like phone numbers (input, answer and traces) ---


def test_nic_numbers_are_redacted_before_the_model_sees_them(client, vector_store):
    _, models = use_orchestrator(vector_store, settings=ON, moderate=never_flagged,
                                 orchestrator=[AIMessage(content="Which field?")])

    chat(client, "My NIC is 912345678V and my number is 0771234567. Should I spray my Minneriya field?")

    sent = models["orchestrator"].received[0][-1].text
    assert "912345678V" not in sent
    assert "0771234567" not in sent
    assert "[REDACTED_NIC]" in sent and "[REDACTED_PHONE]" in sent
    assert "Should I spray my Minneriya field?" in sent  # the question itself is untouched


def test_traces_never_store_a_nic_number():
    data = {"input": "NIC 912345678V or 912345678x", "messages": [{"content": "new NIC 200012345678"}]}

    masked = redact_pii(data)

    assert masked == {
        "input": "NIC [REDACTED_NIC] or [REDACTED_NIC]",
        "messages": [{"content": "new NIC [REDACTED_NIC]"}],
    }


def test_a_nic_that_contains_a_phone_shaped_run_is_hidden_whole():
    # 200712345678 contains 0712345678, which looks like a phone number. NIC must win, or part of it would stay.
    assert redact_pii("NIC 200712345678") == "NIC [REDACTED_NIC]"


def test_ordinary_numbers_in_farming_questions_are_not_redacted():
    text = "Apply 150 kg/ha on 10 October 2026 after 161.6 mm of rain, field SL-PADDY-MINNERIYA, plot 12345."
    assert redact_pii(text) == text


def test_a_nic_in_the_orchestrators_answer_is_redacted(client, vector_store):
    use_orchestrator(vector_store, settings=ON, moderate=never_flagged,
                     orchestrator=[AIMessage(content="Thanks, I noted NIC 912345678V and 0771234567.")])

    body = chat(client, "Hello")

    assert body["answer"] == "Thanks, I noted NIC [REDACTED_NIC] and [REDACTED_PHONE]."


def test_a_nic_in_the_advisory_answer_is_redacted(client, vector_store):
    # The advisory answer goes to the farmer straight from the tool (return_direct), so the orchestrator's own
    # output middleware never sees it. The advisory agent needs its own redaction.
    use_orchestrator(vector_store, settings=ON, moderate=never_flagged,
                     **advisory_says("Wait two days. Farm record owner NIC 912345678V."))

    body = chat(client, "How much urea should I apply?")

    assert body["answer"] == "Wait two days. Farm record owner NIC [REDACTED_NIC]."
