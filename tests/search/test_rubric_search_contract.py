"""Rubric scoring never silently falls back to the official score."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from skydiscover.config import Config
from skydiscover.evaluation import EvaluationResult, RubricDefinition
from skydiscover.search.default_discovery_controller import (
    DiscoveryController,
    DiscoveryControllerInput,
)
from skydiscover.search.utils.discovery_utils import SerializableResult


class FakePool:
    def __init__(self, models):
        self.models_cfg = models


class FakeEvaluator:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    async def evaluate_program(self, *args, **kwargs):
        self.calls += 1
        return self.result


def test_disabled_rubric_preserves_native_endpoint(monkeypatch):
    import skydiscover.search.default_discovery_controller as module

    expected = EvaluationResult(metrics={"combined_score": 0.8}, artifacts={"feedback": "official"})
    native = FakeEvaluator(expected)
    monkeypatch.setattr(module, "LLMPool", FakePool)
    monkeypatch.setattr(module, "create_evaluator", lambda *args, **kwargs: native)
    cfg = Config.from_dict({"rubric": {"enabled": False, "path": "does-not-exist"}})
    controller = DiscoveryController(
        DiscoveryControllerInput(cfg, "unused", SimpleNamespace(programs={}))
    )
    assert asyncio.run(controller.evaluate_candidate("candidate")) is expected
    assert native.calls == 1
    assert controller.rubric_evaluator is None
    assert controller.rubric_scorer_llms is None


def test_enabled_rubric_requires_explicit_diagnostic_before_creating_native_endpoint(monkeypatch):
    import skydiscover.search.default_discovery_controller as module

    native_factory = Mock()
    monkeypatch.setattr(module, "create_evaluator", native_factory)
    cfg = Config.from_dict({"rubric": {"enabled": True}})
    with pytest.raises(ValueError, match="diagnostic_evaluator"):
        DiscoveryController(
            DiscoveryControllerInput(cfg, "official.py", SimpleNamespace(programs={}))
        )
    native_factory.assert_not_called()


def test_initial_rubric_uses_new_schema_and_blocks_unsafe_replacement(tmp_path, monkeypatch):
    import skydiscover.search.default_discovery_controller as module

    path = tmp_path / "rubric.yaml"
    path.write_text(
        "criteria:\n  - name: clarity\n    description: Explain clearly.\n    weight: 4\n    assessment: {type: continuous, guidance: Explain clearly.}\n"
    )
    monkeypatch.setattr(module, "LLMPool", FakePool)
    native_factory = Mock(side_effect=AssertionError("official endpoint must not be created"))
    monkeypatch.setattr(module, "create_evaluator", native_factory)
    cfg = Config.from_dict(
        {"rubric": {"enabled": True, "path": str(path), "scorer_models": [{"name": "fixture"}]}}
    )
    db = SimpleNamespace(programs={})
    diagnostic = FakeEvaluator(EvaluationResult(metrics={}, artifacts={"diagnostic_evidence": {}}))
    controller = DiscoveryController(
        DiscoveryControllerInput(cfg, "diagnostic.py", db, diagnostic_evaluator=diagnostic)
    )
    original = controller.rubric_evaluator.definition
    assert "weight=4" in controller.context_builder._get_system_message()
    db.programs["candidate"] = object()
    changed = RubricDefinition.from_mapping(
        {
            "criteria": [
                {
                    "name": "changed",
                    "description": "Different requirement.",
                    "weight": 1,
                    "assessment": {"type": "continuous", "guidance": "Different requirement."},
                }
            ]
        }
    )
    with pytest.raises(ValueError, match="transactional rescoring"):
        controller.set_active_rubric(changed)
    assert controller.rubric_evaluator.definition is original
    native_factory.assert_not_called()


def test_scoring_failure_stops_segment_and_never_enters_database():
    unavailable = EvaluationResult(
        metrics={}, artifacts={"error": "Scoring unavailable"}, status="scoring_error"
    )
    diagnostic = FakeEvaluator(
        EvaluationResult(metrics={}, artifacts={"diagnostic_evidence": {"runtime": 1}})
    )

    class FailedScorer:
        async def evaluate(self, *args):
            return unavailable

    controller = object.__new__(DiscoveryController)
    controller.evaluator = diagnostic
    controller.rubric_evaluator = FailedScorer()
    controller.shutdown_event = threading.Event()
    controller.database = SimpleNamespace(get_best_program=lambda: "previous-best", add=Mock())

    async def iteration(number, retry_times):
        result = await controller.evaluate_candidate("candidate")
        assert result is unavailable
        return SerializableResult(error=result.artifacts["error"], attempts_used=1)

    controller._run_iteration = iteration
    result = asyncio.run(controller.run_discovery_by_attempts(0, 20))
    assert result == ("previous-best", 1, 1)
    controller.database.add.assert_not_called()
    assert diagnostic.calls == 1
