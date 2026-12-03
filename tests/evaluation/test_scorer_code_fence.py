"""The scorer reads a reply that is exactly one JSON object wrapped in a ``` code block; any other text around the
JSON is still refused."""
import json

from skydiscover.evaluation.rubric import RubricCriterion, _parse_response
from skydiscover.llm.base import LLMResponse

CRITERIA = {"c1": RubricCriterion("n", "d", 5, {"type": "binary", "predicate": "p", "expected": True})}
BODY = json.dumps({"criteria": [{"id": "c1", "evidence": "states it", "actual": True}]})


def parse(text):
    return _parse_response(LLMResponse(text=text, finish_reason="stop"), ["c1"], CRITERIA)


def test_reply_wrapped_in_one_code_block_is_read_like_the_bare_json():
    bare = parse(BODY)
    assert bare == {"c1": {"score": 1.0, "evidence": "states it", "actual": True}}
    for text in (f"```json\n{BODY}\n```", f"```\n{BODY}\n```", f"```json\n{BODY}\n```\n", f"```JSON\n{BODY}```"):
        assert parse(text) == bare, text


def test_other_text_around_the_json_is_still_refused():
    for text in (f"Here is the result:\n```json\n{BODY}\n```", f"```json\n{BODY}\n``` and more", f"{BODY}\n```",
                 f"```json\n{BODY}", "```json\n{\"criteria\": [}\n```"):
        assert parse(text) == {"c1": {"error": "invalid_json"}}, text
