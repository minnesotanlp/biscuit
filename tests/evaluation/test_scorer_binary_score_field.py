"""A binary criterion answered with a "score" instead of "actual": the score says whether the criterion is satisfied
(actual == expected), so 1 reads as satisfied and 0 as not, and a score in [0, 1] reads as satisfied from 0.5 up;
every other form is refused."""
import json

import pytest

from skydiscover.evaluation.rubric import RubricCriterion, _parse_response
from skydiscover.llm.base import LLMResponse

CRITERIA = {
    "pos": RubricCriterion("n", "d", 5, {"type": "binary", "predicate": "p", "expected": True}),
    "neg": RubricCriterion("n", "d", 5, {"type": "binary", "predicate": "error present", "expected": False}),
    "cont": RubricCriterion("n", "d", 5, {"type": "continuous", "guidance": "how fully"}),
}


def parse(rows, requested=None):
    requested = requested or [r["id"] for r in rows]
    return _parse_response(LLMResponse(text=json.dumps({"criteria": rows}), finish_reason="stop"), requested, CRITERIA)


@pytest.mark.parametrize("key,score,actual", [("pos", 1, True), ("pos", 0, False), ("neg", 1, False), ("neg", 0, True),
                                               ("pos", 1.0, True), ("neg", 0.0, True)])
def test_binary_score_of_zero_or_one_reads_as_satisfied_or_not(key, score, actual):
    got = parse([{"id": key, "evidence": "seen", "score": score}])
    assert got == {key: {"score": float(score), "evidence": "seen", "actual": actual}}
    assert got == parse([{"id": key, "evidence": "seen", "actual": actual}])


@pytest.mark.parametrize("key,score,actual", [("pos", 0.75, True), ("pos", 0.5, True), ("pos", 0.4, False), ("pos", 0.9, True),
                                               ("neg", 0.9, False), ("neg", 0.2, True)])
def test_binary_partial_score_reads_as_satisfied_from_one_half(key, score, actual):
    """A score between 0 and 1 reads as satisfied from 0.5 up."""
    got = parse([{"id": key, "evidence": "seen", "score": score}])
    assert got == parse([{"id": key, "evidence": "seen", "actual": actual}])


@pytest.mark.parametrize("value", [1.5, 2, -1, -0.2, True, False, "1", None])
def test_binary_score_outside_zero_to_one_is_refused(value):
    assert parse([{"id": "pos", "evidence": "seen", "score": value}]) == {"pos": {"error": "measurement_unavailable_or_invalid"}}


def test_other_forms_are_still_refused():
    assert parse([{"id": "pos", "evidence": "e", "score": 1, "actual": True}]) == {"pos": {"error": "invalid_measurement_fields"}}
    assert parse([{"id": "pos", "score": 1, "evidence": "e"}]) == {"pos": {"error": "evidence_must_precede_measurement"}}
    assert parse([{"id": "cont", "evidence": "e", "actual": True}]) == {"cont": {"error": "invalid_measurement_fields"}}
    assert parse([{"id": "cont", "evidence": "e", "score": 0.75}]) == {"cont": {"score": 0.75, "evidence": "e"}}
