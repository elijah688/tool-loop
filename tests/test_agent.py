"""The spec for agent.py. All: make test. One step: make test K=step_c. Real Gemini: make live."""

import os

import agent
import pytest
from google.genai import types


def text_response(text):
    content = types.Content(role="model", parts=[types.Part.from_text(text=text)])
    return types.GenerateContentResponse(candidates=[types.Candidate(content=content)])


def call_response(*calls):
    parts = [types.Part.from_function_call(name=name, args=args) for name, args in calls]
    content = types.Content(role="model", parts=parts)
    return types.GenerateContentResponse(candidates=[types.Candidate(content=content)])


class FakeModel:
    """Stands in for Gemini: hands back scripted responses and records every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []  # one (contents, config) per model call

    def __call__(self, contents, config):
        self.requests.append((list(contents), config))
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


def function_responses(contents):
    """The function_response parts in the last message sent to the model."""
    return [p.function_response for p in contents[-1].parts if p.function_response]


def test_step_a_plain_answer():
    fake = FakeModel(text_response("Hi Eli."))
    assert agent.run_agent("hello", generate=fake) == "Hi Eli."
    contents, _ = fake.requests[0]
    assert contents[0].role == "user"
    assert contents[0].parts[0].text == "hello"


def test_step_b_tools_declared_and_auto_calling_off():
    fake = FakeModel(text_response("ok"))
    agent.run_agent("hello", generate=fake)
    _, config = fake.requests[0]
    names = {d.name for tool in config.tools for d in tool.function_declarations}
    assert names == {"get_personal_record", "get_weekly_volume"}
    assert config.automatic_function_calling.disable is True


def test_step_c_tool_runs_and_result_goes_back():
    fake = FakeModel(
        call_response(("get_personal_record", {"exercise": "squat"})),
        text_response("Your best squat is 110 kg x 5."),
    )
    assert agent.run_agent("best squat?", generate=fake) == "Your best squat is 110 kg x 5."
    (result,) = function_responses(fake.requests[1][0])
    assert result.name == "get_personal_record"
    assert "110" in str(result.response)


def test_step_c_model_turn_appended_as_is():
    first = call_response(("get_personal_record", {"exercise": "squat"}))
    fake = FakeModel(first, text_response("done"))
    agent.run_agent("best squat?", generate=fake)
    second_request, _ = fake.requests[1]
    assert second_request[-2] is first.candidates[0].content


def test_step_d_turn_cap():
    fake = FakeModel(call_response(("get_personal_record", {"exercise": "squat"})))
    answer = agent.run_agent("loop forever", generate=fake, max_turns=3)
    assert len(fake.requests) == 3
    assert "too many" in answer.lower()


def test_step_d_unknown_tool_is_an_error_result():
    fake = FakeModel(call_response(("delete_everything", {})), text_response("sorry"))
    assert agent.run_agent("x", generate=fake) == "sorry"
    (result,) = function_responses(fake.requests[1][0])
    assert "error" in result.response


def test_step_d_tool_that_raises_is_an_error_result():
    fake = FakeModel(
        call_response(("get_weekly_volume", {"date": "not-a-date"})),
        text_response("bad date"),
    )
    assert agent.run_agent("x", generate=fake) == "bad date"
    (result,) = function_responses(fake.requests[1][0])
    assert "error" in result.response


def test_step_e_two_calls_in_one_turn_both_answered():
    fake = FakeModel(
        call_response(
            ("get_personal_record", {"exercise": "squat"}),
            ("get_personal_record", {"exercise": "bench"}),
        ),
        text_response("squat 110x5, bench 82.5x5"),
    )
    agent.run_agent("best squat and bench?", generate=fake)
    results = function_responses(fake.requests[1][0])
    assert [r.name for r in results] == ["get_personal_record", "get_personal_record"]
    assert "110" in str(results[0].response)
    assert "82.5" in str(results[1].response)


@pytest.mark.skipif(os.environ.get("LIVE") != "1", reason="real Gemini call; run: make live")
def test_live_best_squat():
    answer = agent.run_agent("What's my best squat ever? Give the weight and reps.")
    assert "110" in answer
