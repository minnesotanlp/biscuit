"""A measurement whose replies stayed unreadable through all attempts is measured again from scratch, at most
`format_failure_rounds` more times. Provider errors are not retried this way; a later round's success is what the answer's measurement key
returns afterwards, so carry-over and resumed runs see it."""
import json

import pytest

from skydiscover.config import RubricConfig
from skydiscover.evaluation.rubric import RubricEvaluator

from tests.evaluation.test_rubric import FakePool, definition, response

BAD = response({"c1": 0.6, "c2": 1.0})
BAD = type(BAD)(text="not json", finish_reason="stop", usage=BAD.usage, response_id="bad")
GOOD = response()


def scorer(pool, rounds, cache=None):
    return RubricEvaluator(definition(), pool, task_statement="Task", cache=cache,
                           config=RubricConfig(format_failure_rounds=rounds))


@pytest.mark.asyncio
async def test_unreadable_replies_get_a_fresh_round_and_the_success_is_kept_under_the_answer_key():
    pool = FakePool(BAD, BAD, BAD, GOOD)
    s = scorer(pool, 2)
    result = await s.evaluate("Answer", evidence={})
    assert result.status == "ok" and result.metrics["combined_score"] == pytest.approx(0.6)
    assert len(pool.calls) == 4
    audit = result.transient_artifacts["rubric_scoring"]
    assert audit["format_round"] == 1 and audit["earlier_rounds"][0]["status"] == "scoring_error"
    assert s.cache[s.measurement_key("Answer", {})].status == "ok"
    again = await s.evaluate("Answer", evidence={})
    assert again.status == "ok" and len(pool.calls) == 4


@pytest.mark.asyncio
async def test_without_rounds_the_failure_stands():
    pool = FakePool(BAD, BAD, BAD, GOOD)
    result = await scorer(pool, 0).evaluate("Answer", evidence={})
    assert result.status == "scoring_error" and len(pool.calls) == 3


@pytest.mark.asyncio
async def test_rounds_are_bounded():
    pool = FakePool(BAD)
    s = scorer(pool, 2)
    result = await s.evaluate("Answer", evidence={})
    assert result.status == "scoring_error" and len(pool.calls) == 9
    assert result.transient_artifacts["rubric_scoring"]["format_round"] == 2
    await s.evaluate("Answer", evidence={})
    assert len(pool.calls) == 9            # exhaustion of every round is cached, as before


@pytest.mark.asyncio
async def test_provider_errors_are_not_retried_by_rounds():
    pool = FakePool(RuntimeError("provider down"))
    result = await scorer(pool, 2).evaluate("Answer", evidence={})
    assert result.status == "scoring_error" and len(pool.calls) == 3


@pytest.mark.asyncio
async def test_a_resumed_scorer_reads_the_later_round_from_its_saved_state():
    pool = FakePool(BAD, BAD, BAD, GOOD)
    s = scorer(pool, 2)
    await s.evaluate("Answer", evidence={})
    fresh = scorer(FakePool(BAD), 2)
    fresh.load_state_dict(json.loads(json.dumps(s.state_dict())))
    result = await fresh.evaluate("Answer", evidence={})
    assert result.status == "ok" and fresh.llm_pool.calls == []


def test_rounds_must_be_a_small_nonnegative_integer():
    for bad in (-1, 3, 1.0, True):
        with pytest.raises(ValueError, match="format_failure_rounds"):
            RubricConfig(format_failure_rounds=bad)
