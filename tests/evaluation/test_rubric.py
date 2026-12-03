"""Binary measurements, honest failures and durable measurement reuse."""

import copy
import json
from dataclasses import replace

import pytest

from skydiscover.config import LLMModelConfig, RubricConfig
from skydiscover.evaluation import EvaluationResult
from skydiscover.evaluation.rubric import RubricCriterion, RubricDefinition, RubricEvaluator
from skydiscover.llm.base import LLMResponse, LLMUsage


def criterion(name="quality", weight=2, assessment=None):
    return RubricCriterion(
        name,
        "Observable " + name,
        weight,
        assessment or {"type": "binary", "predicate": "Shows specific evidence of " + name, "expected": True},
    )


def definition():
    return RubricDefinition((criterion("coverage", 2), criterion("clarity", 3)))


def response(distributions=None, *, evidence=None, finish_reason="stop", **unused):
    # Older recovery fixtures specify symbolic values; their wire response now
    # uses the production numeric protocol, without token probabilities.
    values = distributions if distributions is not None else {"c1": False, "c2": True}
    rows = []
    for key, value in values.items():
        if isinstance(value, dict):
            scale = {"A": 0, "B": 0.25, "C": 0.5, "D": 0.75, "E": 1}
            mass = sum(value.values())
            value = round(sum(scale[label.strip()] * p for label, p in value.items()) / mass, 2)
        rows.append(
            {
                "id": key,
                "evidence": (evidence or {}).get(key, "Specific evidence for " + key),
                **({"actual": value} if isinstance(value, bool) else {"score": value}),
            }
        )
    return LLMResponse(
        text=json.dumps({"criteria": rows}),
        finish_reason=finish_reason,
        usage=LLMUsage(input_tokens=40, output_tokens=20, total_tokens=60),
        response_id="fixture",
    )


class FakePool:
    def __init__(self, *responses):
        self.responses = responses
        self.calls = []
        self.models_cfg = [
            LLMModelConfig(
                name="fixture", api_base="https://example.invalid", api_key="private-fixture-key"
            )
        ]

    async def generate(self, system_message, messages, **kwargs):
        self.calls.append((system_message, copy.deepcopy(messages), kwargs))
        item = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        if isinstance(item, BaseException):
            raise item
        return copy.deepcopy(item)


@pytest.mark.parametrize("weight", [True, False, 0, 11, 2.5, "3", None])
def test_invalid_weight_rejected(weight):
    with pytest.raises(ValueError, match="weight"):
        criterion(weight=weight)


def test_schema_requires_assessment_and_preserves_program_direction():
    with pytest.raises(ValueError, match="fields"):
        RubricDefinition.from_mapping(
            {"criteria": [{"name": "a", "description": "b", "weight": 1}]}
        )
    rubric = definition()
    assert RubricDefinition.from_mapping(rubric.to_dict()) == rubric
    assert rubric.identifier != RubricDefinition(tuple(reversed(rubric.criteria))).identifier
    assert "guidance" in rubric.render_for_generator()
    with pytest.raises(ValueError, match="boolean"):
        criterion(assessment={"type": "binary", "predicate": "fact", "expected": 1})
    with pytest.raises(ValueError, match="unique"):
        RubricDefinition((criterion(), criterion()))


@pytest.mark.asyncio
async def test_numeric_batch_aggregation_and_no_weights_in_measurement():
    pool = FakePool(response())
    result = await RubricEvaluator(definition(), pool, task_statement="Task").evaluate(
        "Answer", evidence={"public": "fact"}
    )
    assert result.status == "ok" and result.metrics["combined_score"] == pytest.approx(0.6)
    payload = json.loads(pool.calls[0][1][0]["content"])
    assert all("weight" not in row for row in payload["rubric"])
    assert pool.calls[0][2]["logprobs"] is False
    assert result.transient_artifacts["rubric_scoring"]["criteria"]["c1"]["score"] == 0.0


@pytest.mark.parametrize(
    "expected,actual,score",
    [(True, True, 1), (True, False, 0), (False, True, 0), (False, False, 1)],
)
@pytest.mark.asyncio
async def test_binary_fact_direction_is_computed_by_program(expected, actual, score):
    rubric = RubricDefinition(
        (
            criterion(
                assessment={
                    "type": "binary",
                    "predicate": "A fact is present",
                    "expected": expected,
                }
            ),
        )
    )
    pool = FakePool(
        LLMResponse(
            text=json.dumps(
                {"criteria": [{"id": "c1", "evidence": "Observed fact", "actual": actual}]}
            ),
            finish_reason="stop",
        )
    )
    result = await RubricEvaluator(rubric, pool).evaluate("Answer")
    assert result.metrics["combined_score"] == score
    assert result.transient_artifacts["rubric_scoring"]["criteria"]["c1"]["actual"] is actual


@pytest.mark.parametrize("value", [None, "yes", -0.1, 1.01, float("nan"), "0.8"])
@pytest.mark.asyncio
async def test_invalid_measurement_never_becomes_zero_or_neutral(value):
    pool = FakePool(response({"c1": value}))
    scorer = RubricEvaluator(
        RubricDefinition((criterion(),)), pool, config=RubricConfig(max_attempts=2)
    )
    first = await scorer.evaluate("Answer")
    assert first.status == "scoring_error" and not first.metrics
    assert (await scorer.evaluate("Answer")).status == "scoring_error"
    assert len(pool.calls) == 2


@pytest.mark.asyncio
async def test_partial_retry_keeps_accepted_items_and_full_measurement_context():
    pool = FakePool(response({"c1": True, "c2": None}), response({"c2": False}))
    result = await RubricEvaluator(definition(), pool).evaluate("Answer")
    assert result.metrics["combined_score"] == pytest.approx(0.4)
    payload = json.loads(pool.calls[1][1][0]["content"])
    assert payload["requested_criteria"] == ["c2"] and len(payload["rubric"]) == 2
    assert result.transient_artifacts["rubric_scoring"]["criteria"]["c1"]["attempts"] == 1


@pytest.mark.asyncio
async def test_weight_only_change_reaggregates_but_content_and_repeat_invalidate():
    pool = FakePool(response())
    cache = {}
    initial = definition()
    first = await RubricEvaluator(initial, pool, cache=cache).evaluate("Answer")
    changed = RubricDefinition((replace(initial.criteria[0], weight=5), initial.criteria[1]))
    second = await RubricEvaluator(changed, pool, cache=cache).evaluate("Answer")
    assert len(pool.calls) == 1 and second.metrics["combined_score"] == pytest.approx(0.375)
    assert second.transient_artifacts["rubric_id"] == changed.identifier
    assert first.metrics["combined_score"] == pytest.approx(0.6)
    content = RubricDefinition(
        (replace(changed.criteria[0], description="A different requirement"), changed.criteria[1])
    )
    scorer = RubricEvaluator(content, pool, cache=cache)
    await scorer.evaluate("Answer")
    await scorer.evaluate("Answer", replicate=1)
    assert len(pool.calls) == 3
    await scorer.evaluate("Answer", replicate=1)
    assert len(pool.calls) == 3
    await RubricEvaluator(content, pool, cache=cache, measurement_epoch="next_phase").evaluate(
        "Answer"
    )
    assert len(pool.calls) == 4


@pytest.mark.asyncio
async def test_state_restores_epoch_and_confirmed_measurements():
    pool = FakePool(response())
    scorer = RubricEvaluator(definition(), pool, measurement_epoch="phase_2")
    await scorer.evaluate("Answer")
    restored = RubricEvaluator(definition(), pool)
    restored.load_state_dict(scorer.state_dict())
    assert restored.measurement_epoch == "phase_2"
    await restored.evaluate("Answer")
    assert len(pool.calls) == 1


@pytest.mark.asyncio
async def test_native_scores_cannot_be_injected_as_diagnostic_evidence():
    scorer = RubricEvaluator(definition(), FakePool(response()))
    with pytest.raises(ValueError, match="diagnostic_evidence"):
        await scorer.evaluate("Answer", EvaluationResult(metrics={"combined_score": 99}))
    result = await scorer.evaluate(
        "Answer",
        EvaluationResult(metrics={"combined_score": 99}, artifacts={"diagnostic_evidence": {}}),
    )
    assert result.metrics["combined_score"] < 1


@pytest.mark.asyncio
async def test_duplicate_or_unrequested_ids_and_rating_before_evidence_rejected():
    for rows in [
        [{"id": "c1", "score": 0.8, "evidence": "late"}],
        [{"id": "c9", "evidence": "wrong ID", "score": 0.8}],
        [{"id": "c1", "evidence": "first", "score": 0.8}] * 2,
    ]:
        scorer = RubricEvaluator(
            RubricDefinition((criterion(),)),
            FakePool(LLMResponse(text=json.dumps({"criteria": rows}), finish_reason="stop")),
            config=RubricConfig(max_attempts=1),
        )
        assert (await scorer.evaluate("Answer")).status == "scoring_error"


@pytest.mark.asyncio
async def test_configured_repeat_mean_is_two_real_draws_and_reuses_draw_cache():
    pool = FakePool(response({'c1': False, 'c2': True}), response({'c1': True, 'c2': True}))
    scorer = RubricEvaluator(definition(), pool, config=RubricConfig(score_repeats=2))
    result = await scorer.evaluate('answer', evidence={'public': 'observation'})
    assert len(pool.calls) == 2
    assert result.metrics['combined_score'] == pytest.approx(0.8)
    assert result.metrics['rubric_c1'] == pytest.approx(0.5)
    audit = result.transient_artifacts['rubric_scoring']
    assert [d['replicate'] for d in audit['draws']] == [0, 1]
    assert audit['criteria']['c1']['replicate_scores'] == [0.0, 1.0]
    state = scorer.state_dict()
    restored = RubricEvaluator(definition(), FakePool(response()), config=RubricConfig(score_repeats=2))
    restored.load_state_dict(state)
    replay = await restored.evaluate('answer', evidence={'public': 'observation'})
    assert replay.metrics == result.metrics and replay.transient_artifacts['rubric_scoring']['cache_hit']
    assert len(restored.llm_pool.calls) == 0


@pytest.mark.asyncio
async def test_explicit_historical_replicate_is_not_nested_repeat():
    pool = FakePool(response())
    scorer = RubricEvaluator(definition(), pool, config=RubricConfig(score_repeats=2))
    result = await scorer.evaluate('historical answer', replicate=1)
    assert result.status == 'ok' and len(pool.calls) == 1
    assert result.transient_artifacts['rubric_scoring']['replicate'] == 1


@pytest.mark.asyncio
async def test_unavailable_repeat_cannot_be_dropped_from_mean():
    pool = FakePool(response(), RuntimeError('unavailable draw'))
    scorer = RubricEvaluator(definition(), pool, config=RubricConfig(score_repeats=2, max_attempts=1))
    result = await scorer.evaluate('answer')
    assert result.status == 'scoring_error' and result.metrics == {}
    assert result.transient_artifacts['repeat_statuses'] == ['ok', 'scoring_error']
    assert any(v.startswith('api_error:') for v in result.transient_artifacts['rubric_scoring']['invalid_criteria'].values())


@pytest.mark.asyncio
async def test_explicit_transfer_reweights_preserves_provenance_and_independent_draws():
    pool = FakePool(response())
    original = definition()
    source = RubricEvaluator(original, pool, measurement_epoch="search")
    first = await source.evaluate("answer", evidence={"public": "fixed"})
    snapshot = copy.deepcopy(source.state_dict())
    weighted = RubricDefinition((replace(original.criteria[0], weight=5), original.criteria[1]))
    target = RubricEvaluator(weighted, pool, measurement_epoch="learning")
    reused = target.reuse_completed_score(
        "answer", evidence={"public": "fixed"}, source_cache=source.cache, source_epoch="search"
    )
    assert reused is not None and reused.metrics["combined_score"] == pytest.approx(0.375)
    result = await target.evaluate("answer", evidence={"public": "fixed"})
    audit = result.transient_artifacts["rubric_scoring"]
    original_audit = first.transient_artifacts["rubric_scoring"]
    assert len(pool.calls) == 1
    assert audit["measurement_epoch"] == "learning" and audit["calls"] == []
    assert audit["reused_from"]["cache_key"] == original_audit["cache_key"]
    assert audit["reused_from"]["call_ids"] == [original_audit["calls"][0]["call_id"]]
    assert source.state_dict() == snapshot
    restored = RubricEvaluator(weighted, pool)
    restored.load_state_dict(target.state_dict())
    await restored.evaluate("answer", evidence={"public": "fixed"})
    assert len(pool.calls) == 1
    # Neither a second replicate nor a fresh holdout epoch inherits this draw.
    await restored.evaluate("answer", evidence={"public": "fixed"}, replicate=1)
    independent = RubricEvaluator(weighted, pool, cache=restored.cache, measurement_epoch="holdout")
    await independent.evaluate("answer", evidence={"public": "fixed"})
    assert len(pool.calls) == 3


@pytest.mark.parametrize("changed", ["answer", "evidence", "task", "criterion", "model", "effort", "max_tokens", "replicate", "epoch"])
@pytest.mark.asyncio
async def test_transfer_requires_matching_full_request(changed):
    source = RubricEvaluator(definition(), FakePool(response()), task_statement="task", measurement_epoch="search")
    await source.evaluate("answer", evidence={"public": "fixed"})
    target = RubricEvaluator(definition(), FakePool(response()), task_statement="task", measurement_epoch="learning")
    answer, evidence, repeat, epoch = "answer", {"public": "fixed"}, 0, "search"
    if changed == "answer": answer = "other answer"
    if changed == "evidence": evidence = {"public": "different"}
    if changed == "task": target.task_statement = "different task"
    if changed == "criterion":
        target.definition = RubricDefinition((replace(definition().criteria[0], description="different"), definition().criteria[1]))
    if changed == "model": target.llm_pool.models_cfg[0].name = "different"
    if changed == "effort": target.config.reasoning_effort = "low" if source.config.reasoning_effort != "low" else "high"
    if changed == "max_tokens": target.config.max_tokens += 1
    if changed == "replicate": repeat = 1
    if changed == "epoch": epoch = "unrelated"
    assert target.reuse_completed_score(
        answer, evidence=evidence, source_cache=source.cache, source_epoch=epoch, replicate=repeat
    ) is None
    assert target.cache == {} and target.llm_pool.calls == []


@pytest.mark.asyncio
async def test_transfer_never_overwrites_progress_or_imports_failure():
    pool = FakePool(response())
    source = RubricEvaluator(definition(), pool, measurement_epoch="search")
    await source.evaluate("answer")
    target = RubricEvaluator(definition(), pool, measurement_epoch="learning")
    reused = target.reuse_completed_score("answer", source_cache=source.cache, source_epoch="search")
    key = reused.transient_artifacts["rubric_scoring"]["cache_key"]
    target.cache.clear()
    target.progress[key] = {"inflight": {"call_id": "pending"}}
    assert target.reuse_completed_score("answer", source_cache=source.cache, source_epoch="search") is None
    assert target.progress[key]["inflight"]["call_id"] == "pending"
    target.progress.clear()
    next(iter(source.cache.values())).status = "scoring_error"
    assert target.reuse_completed_score("answer", source_cache=source.cache, source_epoch="search") is None
    assert target.cache == {}


def three():
    return RubricDefinition((criterion("coverage", 2), criterion("clarity", 3), criterion("depth", 4)))


async def prior_measurement(epoch="search"):
    scorer = RubricEvaluator(three(), FakePool(response({"c1": True, "c2": True, "c3": False})), measurement_epoch=epoch)
    return await scorer.evaluate("answer", evidence={"public": "fixed"})


@pytest.mark.asyncio
async def test_carry_over_judges_only_criteria_with_new_text():
    """A rubric change keeps this answer's judgments on criteria whose scorer-visible text is unchanged;
    the scorer sees the whole new rubric and is asked only for the rest."""
    prior = await prior_measurement()
    old = three()
    new = RubricDefinition((replace(old.criteria[1], weight=5),                       # clarity: same text, new weight
                            replace(old.criteria[0], description="Observable coverage of every claim"),   # new text
                            criterion("novelty", 1)))                                   # new; depth removed
    pool = FakePool(response({"c2": False, "c3": True}))
    scorer = RubricEvaluator(new, pool, measurement_epoch="stage/12")
    seeded = scorer.carry_over_unchanged("answer", evidence={"public": "fixed"}, prior_definition=old, prior_result=prior)
    assert seeded == {"carried": ["c1"], "pending": ["c2", "c3"]}
    result = await scorer.evaluate("answer", evidence={"public": "fixed"})
    payload = json.loads(pool.calls[0][1][0]["content"])
    assert len(pool.calls) == 1 and payload["requested_criteria"] == ["c2", "c3"] and len(payload["rubric"]) == 3
    assert result.status == "ok" and result.metrics["rubric_c1"] == 1.0
    assert result.metrics["combined_score"] == pytest.approx((5 * 1.0 + 2 * 0.0 + 1 * 1.0) / 8)
    audit = result.transient_artifacts["rubric_scoring"]
    prior_audit = prior.transient_artifacts["rubric_scoring"]
    assert audit["carried_over"] == {"c1": {"cache_key": prior_audit["cache_key"], "criterion": "c2"}}
    assert audit["criteria"]["c1"]["evidence"] == prior_audit["criteria"]["c2"]["evidence"]
    assert "Specific evidence for c2" in result.artifacts["feedback"].split("c2. ")[0]   # the carried evidence is shown


@pytest.mark.asyncio
async def test_carry_over_without_new_text_needs_no_call():
    prior = await prior_measurement()
    old = three()
    new = RubricDefinition((replace(old.criteria[2], weight=1), old.criteria[0]))      # reordered, reweighted, one removed
    pool = FakePool(response())
    scorer = RubricEvaluator(new, pool, measurement_epoch="stage/12")
    assert scorer.carry_over_unchanged("answer", evidence={"public": "fixed"}, prior_definition=old,
                                       prior_result=prior) == {"carried": ["c1", "c2"], "pending": []}
    result = await scorer.evaluate("answer", evidence={"public": "fixed"})
    assert pool.calls == [] and result.status == "ok"
    assert result.metrics["combined_score"] == pytest.approx((1 * 0.0 + 2 * 1.0) / 3)
    again = await scorer.evaluate("answer", evidence={"public": "fixed"})          # cached like any measurement
    assert again.metrics == result.metrics and pool.calls == []


@pytest.mark.asyncio
async def test_carry_over_is_persisted_and_resumes_with_only_the_rest():
    prior = await prior_measurement()
    old = three()
    new = RubricDefinition((old.criteria[0], criterion("novelty", 1)))
    scorer = RubricEvaluator(new, FakePool(response()), measurement_epoch="stage/12")
    scorer.carry_over_unchanged("answer", evidence={"public": "fixed"}, prior_definition=old, prior_result=prior)
    pool = FakePool(response({"c2": True}))
    restored = RubricEvaluator(new, pool)
    restored.load_state_dict(scorer.state_dict())
    result = await restored.evaluate("answer", evidence={"public": "fixed"})
    assert [json.loads(c[1][0]["content"])["requested_criteria"] for c in pool.calls] == [["c2"]]
    assert result.metrics["rubric_c1"] == 1.0


@pytest.mark.asyncio
async def test_carry_over_never_replaces_a_measurement_or_imports_a_failure():
    prior = await prior_measurement()
    old = three()
    new = RubricDefinition((old.criteria[0], criterion("novelty", 1)))
    scorer = RubricEvaluator(new, FakePool(response({"c1": 0.1, "c2": 0.5})), measurement_epoch="stage/12")
    await scorer.evaluate("answer", evidence={"public": "fixed"})                 # already measured under the new rubric
    assert scorer.carry_over_unchanged("answer", evidence={"public": "fixed"}, prior_definition=old, prior_result=prior) is None
    scorer.cache.clear()
    key = scorer.measurement_key("answer", evidence={"public": "fixed"})
    scorer.progress[key] = {"inflight": {"call_id": "pending"}}
    assert scorer.carry_over_unchanged("answer", evidence={"public": "fixed"}, prior_definition=old, prior_result=prior) is None
    assert scorer.progress[key] == {"inflight": {"call_id": "pending"}}
    scorer.progress.clear()
    failed = copy.deepcopy(prior)
    failed.status = "scoring_error"
    assert scorer.carry_over_unchanged("answer", evidence={"public": "fixed"}, prior_definition=old, prior_result=failed) is None
    unrelated = RubricDefinition((criterion("tone", 2), criterion("format", 1)))
    other = RubricEvaluator(unrelated, FakePool(response()), measurement_epoch="stage/12")
    assert other.carry_over_unchanged("answer", evidence={"public": "fixed"}, prior_definition=old, prior_result=prior) is None
    assert scorer.progress == {} and other.progress == {}


@pytest.mark.asyncio
async def test_carry_over_needs_the_prior_rubric_and_one_draw():
    prior = await prior_measurement()
    scorer = RubricEvaluator(three(), FakePool(response()), measurement_epoch="stage/12")
    with pytest.raises(ValueError, match="prior rubric"):
        scorer.carry_over_unchanged("answer", evidence={"public": "fixed"}, prior_definition=definition(), prior_result=prior)
    repeated = RubricEvaluator(three(), FakePool(response()), config=RubricConfig(score_repeats=2), measurement_epoch="x")
    with pytest.raises(ValueError, match="one draw"):
        repeated.carry_over_unchanged("answer", evidence={"public": "fixed"}, prior_definition=three(), prior_result=prior)
