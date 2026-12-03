"""The scorer system prompt asks for binary verdicts only: every criterion is a yes/no assertion."""
import asyncio
import json

import pytest

from skydiscover.evaluation import rubric as RB
from skydiscover.evaluation.rubric import RubricCriterion, RubricDefinition, RubricEvaluator
from skydiscover.llm.base import LLMResponse
from tests.evaluation.test_rubric import FakePool


def binary_definition():
    return RubricDefinition((
        RubricCriterion("pos", "States the dose", 5, {"type": "binary", "predicate": "States the dose", "expected": True}),
        RubricCriterion("neg", "Recommends X early", 7, {"type": "binary", "predicate": "Recommends X early", "expected": False}),
    ))


def reply():
    rows = [{"id": "c1", "evidence": "dose given", "actual": True}, {"id": "c2", "evidence": "not recommended", "actual": False}]
    return LLMResponse(text=json.dumps({"criteria": rows}), finish_reason="stop")


def test_prompt_has_only_the_binary_format():
    p = RB._LLM_SYSTEM_MESSAGE
    for gone in ("0.75", "anchors are not bins", "continuous", '"score"'):
        assert gone not in p
    for kept in ("For binary items report the predicate's actual truth", "Do not claim unobserved execution",
                 '{"criteria":[{"id":"c1","evidence":"observed fact","actual":true}]}', RB.TASK_QUALITY_PRIORITIES):
        assert kept in p


def test_prompt_is_sent_and_direction_is_applied_by_the_program():
    pool = FakePool(reply())
    result = asyncio.run(RubricEvaluator(binary_definition(), pool, "Task").evaluate("Answer"))
    assert pool.calls[0][0] == RB._LLM_SYSTEM_MESSAGE
    assert result.metrics["combined_score"] == 1.0


def test_scorer_refuses_a_continuous_criterion():
    mixed = RubricDefinition((RubricCriterion("q", "Quality", 2, {"type": "continuous", "guidance": "how well"}),))
    with pytest.raises(ValueError):
        asyncio.run(RubricEvaluator(mixed, FakePool(reply()), "Task").evaluate("A"))
