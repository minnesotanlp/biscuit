"""Contract for the additive attempt-budget controller interface."""

import asyncio
from types import SimpleNamespace

from skydiscover.search.default_discovery_controller import DiscoveryController
from skydiscover.search.utils.discovery_utils import SerializableResult


def test_attempt_budget_segment_caps_final_retry_allowance():
    controller = object.__new__(DiscoveryController)
    controller.shutdown_event = SimpleNamespace(is_set=lambda: False)
    controller.database = SimpleNamespace(get_best_program=lambda: "best")
    retry_allowances = []
    processed = []
    callbacks = []

    async def failed_iteration(iteration, retry_times):
        retry_allowances.append(retry_times)
        return SerializableResult(
            iteration=iteration,
            attempts_used=retry_times,
            error="invalid candidate",
        )

    controller._run_iteration = failed_iteration
    controller._process_iteration_result = (
        lambda result, iteration, checkpoint_callback: processed.append(
            (iteration, result.attempts_used)
        )
    )

    result = asyncio.run(
        controller.run_discovery_by_attempts(
            start_iteration=20,
            max_candidate_generations=5,
            retry_times=3,
            result_callback=callbacks.append,
        )
    )

    assert result == ("best", 5, 22)
    assert retry_allowances == [3, 2]
    assert processed == [(20, 3), (21, 2)]
    assert [item.attempts_used for item in callbacks] == [3, 2]
    assert not hasattr(controller, "_record_iteration_event")
