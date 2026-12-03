"""
Discovery controller for running discovery processes.

Provides the default execution loop for discovery processes (sample → prompt → LLM → evaluate).
Subclasses only need to override ``run_discovery`` to change orchestration
(e.g. co-evolution interleaves solution and search-algorithm evolution).
"""

import asyncio
import copy
import hashlib
import json
import logging
import multiprocessing as mp
import os
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from skydiscover.config import Config
from skydiscover.context_builder.default import DefaultContextBuilder
from skydiscover.context_builder.evox import EvoxContextBuilder
from skydiscover.evaluation import (
    EvaluationResult,
    RubricDefinition,
    RubricEvaluator,
    create_evaluator,
)
from skydiscover.evaluation.llm_judge import LLMJudge
from skydiscover.evaluation.rubric import scoring_task_view
from skydiscover.llm.base import LLMResponse, LLMUsage
from skydiscover.llm.llm_pool import LLMPool
from skydiscover.search.base_database import Program, ProgramDatabase
from skydiscover.search.utils.discovery_utils import SerializableResult, build_image_content
from skydiscover.utils.code_utils import (
    apply_diff,
    extract_diffs,
    format_diff_summary,
    parse_full_rewrite,
)

logger = logging.getLogger(__name__)


@dataclass
class DiscoveryControllerInput:
    """Input to the discovery controller"""

    config: Config
    evaluation_file: str
    database: ProgramDatabase
    file_suffix: str = ".py"
    output_dir: Optional[str] = None
    evaluator_env_vars: Optional[Dict[str, str]] = None
    diagnostic_evaluator: Optional[Any] = None
    record_call: Optional[Callable[[Dict[str, Any]], None]] = None
    active_rubric: Optional[RubricDefinition] = None
    record_step: Optional[Callable[[dict], None]] = None
    official_evaluator: Optional[Any] = None
    check_call_budget: Optional[Callable[[], None]] = None


class DiscoveryController:
    """
    Discovery controller with a default sequential execution strategy.

    Handles the full generate-evaluate cycle: prompt building, LLM calls,
    response parsing, evaluation, and result processing.

    The default ``run_discovery`` runs iterations sequentially.  Subclasses
    (e.g. CoEvolutionController) can override it for different orchestration
    while reusing the shared iteration primitives.
    """

    def __init__(self, controller_input: DiscoveryControllerInput):
        self.config = controller_input.config
        self.evaluation_file = controller_input.evaluation_file
        self.database = controller_input.database
        self.file_suffix = controller_input.file_suffix
        self.output_dir = controller_input.output_dir
        self.evaluator_env_vars = controller_input.evaluator_env_vars
        self.record_call = controller_input.record_call
        self.check_call_budget = controller_input.check_call_budget
        self._operation_lock = asyncio.Lock()
        self.rubric_update = None
        self.rubric_versions = {}
        self.record_step = controller_input.record_step
        self.diagnostic_cache = {}
        if self.config.rubric.enabled:
            if controller_input.official_evaluator is not None:
                raise ValueError("Rubric online evaluation cannot receive an official evaluator")
            if self.config.agentic.enabled:
                raise ValueError(
                    "Rubric search uses explicit task views, not codebase-reading agents"
                )
            if controller_input.diagnostic_evaluator is None:
                raise ValueError("Rubric search requires an explicit diagnostic_evaluator")
            if self.config.evaluator.inject_evaluator_context:
                raise ValueError("Rubric search cannot inject evaluator source into prompts")

        self.shutdown_event = mp.Event()
        self.early_stopping_triggered = False

        self.llms = LLMPool(self.config.llm.models)
        self.evaluator_llms = LLMPool(self.config.llm.evaluator_models)
        self.guide_llms = LLMPool(self.config.llm.guide_models)

        self._init_context_builder()

        self.config.evaluator.evaluation_file = self.evaluation_file
        self.config.evaluator.file_suffix = self.file_suffix
        self.config.evaluator.is_image_mode = self.config.language == "image"

        llm_judge = None
        if self.config.evaluator.llm_as_judge:
            ctx = DefaultContextBuilder(self.config)
            ctx.set_templates("evaluator_system_message")
            llm_judge = LLMJudge(self.evaluator_llms, ctx, self.database)

        self.evaluator = (
            controller_input.diagnostic_evaluator
            if self.config.rubric.enabled
            else (
                controller_input.official_evaluator
                if controller_input.official_evaluator is not None
                else create_evaluator(
                    self.config.evaluator,
                    llm_judge=llm_judge,
                    max_concurrent=max(self.config.max_parallel_iterations, 4),
                    env_vars=controller_input.evaluator_env_vars,
                )
            )
        )
        self.rubric_scorer_llms: Optional[LLMPool] = None
        self.rubric_evaluator: Optional[RubricEvaluator] = None

        self.agentic_generator = None
        if self.config.agentic.enabled:
            from skydiscover.llm.agentic_generator import AgenticGenerator

            self.agentic_generator = AgenticGenerator(self.llms, self.config.agentic)
            logger.info(f"Agentic mode enabled (codebase: {self.config.agentic.codebase_root})")

        self.num_context_programs = controller_input.config.search.num_context_programs

        self.monitor_callback: Optional[Callable] = None
        self.feedback_reader: Optional[Any] = None
        self._prompt_context: Dict[str, Any] = {}

        # Load evaluator/task description and inject into system message so
        # the LLM knows what problem to solve (especially for from-scratch).
        self._inject_evaluator_context()

        if self.config.rubric.enabled:
            if not self.config.rubric.path and controller_input.active_rubric is None:
                raise ValueError("rubric.enabled requires rubric.path")
            definition = controller_input.active_rubric or RubricDefinition.from_yaml(
                self.config.rubric.path
            )
            if self.config.rubric.scorer_models:
                self.rubric_scorer_llms = LLMPool(self.config.rubric.scorer_models)
            if self.rubric_scorer_llms is None:
                raise ValueError("Rubric scoring requires rubric.scorer_models")
            self.set_active_rubric(definition)
            logger.info("Rubric evaluation enabled: rubric=%s", definition.identifier)
        logger.info(
            f"DiscoveryController initialized: num_context_programs={self.num_context_programs}"
        )

    def close(self):
        """Release resources held by the evaluator (e.g. Docker containers)."""
        if hasattr(self.evaluator, "close"):
            self.evaluator.close()
        for pool_name in ("llms", "evaluator_llms", "guide_llms", "rubric_scorer_llms"):
            for model in getattr(getattr(self, pool_name, None), "models", []):
                client = getattr(model, "client", None)
                if client is not None:
                    client.close()

    # ------------------------------------------------------------------
    # Initialisation helpers

    async def evaluate_candidate(
        self,
        program_solution: str,
        program_id: str = "",
        mode: str = "train",
        *,
        new_candidate: bool = False,
    ) -> EvaluationResult:
        """Evaluate with either the official endpoint or explicit diagnostic evidence."""
        if self.rubric_evaluator is None:
            try:
                result = await self.evaluator.evaluate_program(
                    program_solution, program_id, mode=mode
                )
            except Exception:
                if self.record_step is not None:
                    self.shutdown_event.set()
                raise
            if self.record_step is not None and not result.official_score_available:
                result.status = "scoring_error"
                result.artifacts.setdefault("error", "Official evaluation unavailable")
                # A regular child may still recover in this iteration's bounded retries.
                # Seed/standalone evaluation failures remain immediately terminal.
                if not new_candidate:
                    self.shutdown_event.set()
            return result
        try:
            key = hashlib.sha256(program_solution.encode()).hexdigest()
            if not hasattr(self, "diagnostic_cache"):
                self.diagnostic_cache = {}
            diagnostic = copy.deepcopy(self.diagnostic_cache.get(key))
            if diagnostic is None:
                diagnostic = await self.evaluator.evaluate_program(
                    program_solution, program_id, mode=mode
                )
                if diagnostic.status != "scoring_error":
                    self.diagnostic_cache[key] = copy.deepcopy(diagnostic)
                self._step({"event": "diagnostic_completed"})
            result = await self.rubric_evaluator.evaluate(program_solution, diagnostic)
            if diagnostic.transient_artifacts:
                result.transient_artifacts["diagnostic_trace"] = diagnostic.transient_artifacts
        except Exception:
            self.shutdown_event.set()
            raise
        if result.status == "scoring_error":
            if self._can_skip_candidate_scoring_failure(result, diagnostic, new_candidate):
                result.transient_artifacts["scoring_failure_disposition"] = "skipped_new_candidate"
            else:
                self.shutdown_event.set()
        return result

    def _can_skip_candidate_scoring_failure(self, result, diagnostic, new_candidate):
        if (
            not new_candidate
            or self.config.rubric.candidate_scoring_failure_policy != "skip"
            or diagnostic.status != "ok"
        ):
            return False
        audit = result.transient_artifacts.get("rubric_scoring", {})
        failures = audit.get("invalid_criteria", {})
        attempts = audit.get("attempts", {})
        return bool(failures) and all(
            isinstance(reason, str)
            and not reason.startswith(("api_error:", "unconfirmed"))
            and attempts.get(cid, 0) >= self.config.rubric.max_attempts
            for cid, reason in failures.items()
        )

    def set_active_rubric(self, definition: Optional[RubricDefinition]) -> None:
        """Initialize a rubric; changing a scored population requires full rescoring."""
        if not self.config.rubric.enabled:
            if definition is not None:
                raise ValueError("Cannot activate a rubric when rubric.enabled is false")
            return
        if definition is None or self.rubric_scorer_llms is None:
            raise ValueError("Rubric search requires a definition and scorer_models")
        if self.database.programs:
            # Use replace_rubric() to prepare all scores and indexes before switching.
            raise ValueError("Cannot replace a populated rubric without transactional rescoring")
        self.rubric_evaluator = self._new_rubric_evaluator(definition)
        self.rubric_versions[definition.identifier] = definition.to_dict()
        self.context_builder.set_system_context("rubric", definition.render_for_generator())

    def _new_rubric_evaluator(self, definition, cache=None, measurement_epoch=None):
        return RubricEvaluator(
            definition,
            self.rubric_scorer_llms,
            task_statement=scoring_task_view(self.config),
            config=self.config.rubric,
            check_call_budget=self.check_call_budget,
            cache=cache,
            measurement_epoch=(
                measurement_epoch
                if measurement_epoch is not None
                else (
                    self.rubric_evaluator.measurement_epoch if self.rubric_evaluator else "initial"
                )
            ),
            progress=(
                self.rubric_evaluator.progress
                if cache is not None and self.rubric_evaluator is not None
                else None
            ),
            record_call=(
                (lambda event: self.record_call({**event, "role": "rubric_score"}))
                if self.record_call
                else None
            ),
        )

    def _step(self, event):
        callback = getattr(self, "record_step", None)
        if callback:
            callback(event)

    async def replace_rubric(
        self,
        definition: RubricDefinition,
        *,
        before_commit=None,
        measurement_epoch=None,
        semaphore=None,
    ):
        """Prepare all scores and indexes, then commit without an await in the swap.

        Failed target scores remain in the versioned cache for accounting/recovery;
        the active rubric, population, RNG and indexes are unchanged on failure.
        """
        async with self._operation_lock:
            if not self.config.rubric.enabled or self.rubric_evaluator is None:
                raise ValueError("Rubric replacement requires an active rubric scorer")
            if not hasattr(self.database, "rebuild_score_indexes"):
                raise ValueError("This backend does not support transactional rubric replacement")
            old = self.rubric_evaluator.definition
            epoch = (
                self.rubric_evaluator.measurement_epoch
                if measurement_epoch is None
                else str(measurement_epoch)
            )
            if (
                definition.identifier == old.identifier
                and epoch == self.rubric_evaluator.measurement_epoch
            ):
                return {"status": "unchanged", "rubric_id": old.identifier}
            source_state = self.database.export_state()
            staged = copy.deepcopy(self.database)
            self.rubric_versions.setdefault(definition.identifier, definition.to_dict())
            previous_scores = {
                pid: p.metrics["combined_score"] for pid, p in staged.programs.items()
            }
            scorer = self._new_rubric_evaluator(
                definition, cache=self.rubric_evaluator.cache, measurement_epoch=epoch
            )
            self.rubric_update = {
                "source": old.identifier,
                "target": definition.to_dict(),
                "target_id": definition.identifier,
                "measurement_epoch": epoch,
                "status": "preparing",
                "completed_ids": [],
            }
            try:
                staged.rebuild_score_indexes(previous_scores)
                programs = list(staged.programs.items())
                measurement_locks = {}

                async def measure(pid, program):
                    if (
                        program.metadata.get("rubric_id") != old.identifier
                        or "diagnostic_evidence" not in program.artifacts
                    ):
                        raise ValueError(
                            "Population lacks current rubric provenance or fixed evidence"
                        )
                    measurement_key = (
                        program.solution,
                        json.dumps(program.artifacts["diagnostic_evidence"], sort_keys=True),
                    )
                    lock = measurement_locks.setdefault(measurement_key, asyncio.Lock())
                    async with lock:
                        if semaphore is None:
                            return await scorer.evaluate(
                                program.solution, evidence=program.artifacts["diagnostic_evidence"]
                            )
                        async with semaphore:
                            return await scorer.evaluate(
                                program.solution, evidence=program.artifacts["diagnostic_evidence"]
                            )

                if semaphore is None:
                    measured = [await measure(pid, program) for pid, program in programs]
                else:
                    measured = await asyncio.gather(
                        *[measure(pid, program) for pid, program in programs],
                        return_exceptions=True,
                    )
                    for result in measured:
                        if isinstance(result, BaseException):
                            raise result
                for (pid, program), result in zip(programs, measured):
                    if result.status != "ok":
                        raise RuntimeError(f"Rubric replacement scoring unavailable for {pid}")
                    program.metadata.setdefault("rubric_measurement_history", {})[
                        old.identifier + ":" + self.rubric_evaluator.measurement_epoch
                    ] = {
                        "metrics": copy.deepcopy(program.metrics),
                        "artifacts": copy.deepcopy(program.artifacts),
                    }
                    history = program.metadata.setdefault("rubric_history", {})
                    history.setdefault(
                        old.identifier,
                        {
                            "metrics": copy.deepcopy(program.metrics),
                            "artifacts": copy.deepcopy(program.artifacts),
                            "parent_metrics": copy.deepcopy(program.metadata.get("parent_metrics")),
                            "parent_rubric_id": program.metadata.get("parent_rubric_id"),
                        },
                    )
                    program.metrics = copy.deepcopy(result.metrics)
                    program.artifacts = copy.deepcopy(result.artifacts)
                    program.metadata.update(self._private_evaluation_metadata(result))
                    history[definition.identifier] = {
                        "metrics": copy.deepcopy(result.metrics),
                        "artifacts": copy.deepcopy(result.artifacts),
                    }
                    self.rubric_update["completed_ids"].append(pid)
                for program in staged.programs.values():
                    parent = staged.programs.get(program.parent_id)
                    program.metadata["parent_metrics"] = (
                        copy.deepcopy(parent.metrics) if parent else {}
                    )
                    program.metadata["parent_rubric_id"] = definition.identifier if parent else None
                staged.rebuild_score_indexes(previous_scores)
                if self.database.export_state() != source_state:
                    raise RuntimeError("Database changed during rubric preparation")
                context_builder = copy.deepcopy(self.context_builder)
                context_builder.set_system_context("rubric", definition.render_for_generator())
                if before_commit:
                    before_commit(staged, scorer)
                self.database = staged
                self.rubric_evaluator = scorer
                self.rubric_versions[definition.identifier] = definition.to_dict()
                self.context_builder = context_builder
                self._prompt_context = {}
                self.rubric_update["status"] = "committed"
                self.shutdown_event.clear()
                return copy.deepcopy(self.rubric_update)
            except BaseException as exc:
                self.rubric_update["status"] = "failed"
                self.rubric_update["error_type"] = type(exc).__name__
                self.shutdown_event.set()
                raise

    def keep_current_rubric(self):
        """Explicitly abandon a failed update; its audit/cache are retained."""
        if self._operation_lock.locked():
            raise RuntimeError("A controller operation is still active")
        if not self.rubric_update or self.rubric_update["status"] not in ("failed", "preparing"):
            raise ValueError("No failed rubric update to abandon")
        self.rubric_update["status"] = "abandoned"
        self.shutdown_event.clear()

    @staticmethod
    def _private_evaluation_metadata(result: EvaluationResult) -> Dict[str, Any]:
        metadata: Dict[str, Any] = {}
        if result.transient_artifacts.get("rubric_id"):
            metadata["rubric_id"] = result.transient_artifacts["rubric_id"]
        audit = result.transient_artifacts.get("rubric_scoring", {})
        if audit.get("cache_key"):
            metadata["rubric_score_cache_key"] = audit["cache_key"]
        return metadata

    # ------------------------------------------------------------------

    def _inject_evaluator_context(self):
        """Load evaluator/task description and prepend to the system message.

        For Harbor tasks this loads instruction.md; for containerized benchmarks
        it loads the evaluator source files. The content gives the LLM essential
        context about the problem it needs to solve.

        Controlled by ``evaluator.inject_evaluator_context`` (default False).
        """
        if not self.config.evaluator.inject_evaluator_context:
            return

        from skydiscover.search.utils.discovery_utils import load_evaluator_code

        task_description = load_evaluator_code(self.evaluation_file)
        if not task_description:
            return

        ctx = self.config.context_builder
        existing = ctx.system_message or ""
        # Prepend the task description so the LLM always sees it.
        ctx.system_message = (
            f"# Task Description\n\n{task_description}\n\n{existing}"
            if existing
            else f"# Task Description\n\n{task_description}"
        )

    def _init_context_builder(self):
        """Initialize the appropriate context builder based on config."""
        if getattr(self.config.context_builder, "template", "default") == "evox":
            self.context_builder = EvoxContextBuilder(self.config)
            template_name = "search_evolution_user_message"
            self.context_builder.set_templates(user_template=template_name)
        else:
            self.context_builder = DefaultContextBuilder(self.config)

    async def _call_llm(
        self, system_message: str, user_message: str, *, messages=None, call_context=None, **kwargs
    ) -> LLMResponse:
        """Send original task messages and record one logical generation request."""
        messages = (
            copy.deepcopy(messages)
            if messages is not None
            else [{"role": "user", "content": user_message}]
        )
        event = {
            "call_id": str(uuid.uuid4()),
            "role": "solution_generation",
            "call_level": "llm_generate",
            "context": call_context or {},
            "started_at": datetime.now(timezone.utc).isoformat(),
            "models": [
                {
                    key: getattr(model, key, None)
                    for key in ("name", "max_tokens", "reasoning_effort", "retries")
                }
                for model in self.config.llm.models
            ],
        }
        if self.record_call:
            self.record_call({**event, "event": "started"})
        started = time.monotonic()
        try:
            if self.agentic_generator and not kwargs.get("image_output"):
                if len(messages) != 1 or messages[0]["role"] != "user":
                    raise ValueError("Agentic generation cannot flatten a multi-turn task")
                text = await self.agentic_generator.generate(system_message, user_message)
                response = (
                    LLMResponse(text=text)
                    if text
                    else await self.llms.generate(system_message, messages, **kwargs)
                )
            else:
                response = await self.llms.generate(system_message, messages, **kwargs)
        except Exception as exc:
            if self.record_call:
                self.record_call(
                    {
                        **event,
                        "event": "finished",
                        "status": "api_error",
                        "error_type": type(exc).__name__,
                        "status_code": getattr(exc, "status_code", None),
                        "usage": None,
                        "wall_seconds": time.monotonic() - started,
                    }
                )
            raise RuntimeError(f"Model request failed ({type(exc).__name__})") from None
        if self.record_call:
            self.record_call(
                {
                    **event,
                    "event": "finished",
                    "status": "returned",
                    "response_id": response.response_id,
                    "response": {
                        "text": response.text,
                        "finish_reason": response.finish_reason,
                        "response_id": response.response_id,
                        "model": response.model,
                        "usage": response.usage.to_dict() if response.usage else None,
                    },
                    "model": response.model,
                    "finish_reason": response.finish_reason,
                    "usage": response.usage.to_dict() if response.usage else None,
                    "wall_seconds": time.monotonic() - started,
                }
            )
        return response

    # ------------------------------------------------------------------
    # Main discovery loop
    # ------------------------------------------------------------------

    async def run_discovery(
        self,
        start_iteration: int,
        max_iterations: int,
        checkpoint_callback: Optional[Callable[[int], None]] = None,
        post_process_result: Optional[bool] = True,
        retry_times: Optional[int] = 3,
    ) -> Optional[Union[Program, SerializableResult]]:
        """
        Run the discovery process.

        When ``config.max_parallel_iterations == 1`` (default), iterations
        run sequentially — same behaviour as before.

        When ``> 1``, up to *N* iterations run concurrently as asyncio
        tasks, bounded by a semaphore.  Generation and evaluation naturally
        overlap across iterations: while iteration *i* evaluates, iteration
        *i+1* can generate, and iteration *i+2* can sample.

        Args:
            start_iteration: The iteration to start from.
            max_iterations: The number of iterations to run.
            checkpoint_callback: Optional callback for checkpointing.
            post_process_result: If True, add results to the database and
                return the best Program.  If False, return the raw
                ``SerializableResult`` from the last iteration.
            retry_times: Number of retry attempts per iteration.

        Returns:
            Best ``Program`` found (post_process_result=True) or raw
            ``SerializableResult`` (post_process_result=False).
        """
        max_parallel = self.config.max_parallel_iterations

        if max_parallel > 1:
            return await self._run_discovery_parallel(
                start_iteration,
                max_iterations,
                checkpoint_callback,
                post_process_result,
                retry_times,
                max_parallel,
            )

        return await self._run_discovery_sequential(
            start_iteration,
            max_iterations,
            checkpoint_callback,
            post_process_result,
            retry_times,
        )

    # ------------------------------------------------------------------
    # Sequential loop (original behaviour, max_parallel_iterations=1)
    # ------------------------------------------------------------------

    async def _run_discovery_sequential(
        self,
        start_iteration: int,
        max_iterations: int,
        checkpoint_callback: Optional[Callable[[int], None]] = None,
        post_process_result: Optional[bool] = True,
        retry_times: Optional[int] = 3,
    ) -> Optional[Union[Program, SerializableResult]]:
        total_iterations = start_iteration + max_iterations

        result = None
        for iteration in range(start_iteration, total_iterations):
            if self.shutdown_event.is_set():
                logger.info("Shutdown requested, stopping discovery loop early")
                break

            try:
                result = await self._run_iteration(iteration, retry_times=retry_times)
                if result.error:
                    logger.warning(f"Iteration {iteration} failed: {result.error}")
                    continue

                if post_process_result:
                    self._process_iteration_result(result, iteration, checkpoint_callback)

            except Exception as e:
                logger.exception(f"Error in iteration {iteration}: {e}")

        if not post_process_result:
            return result

        return self._finalize_discovery()

    async def run_discovery_by_attempts(
        self,
        start_iteration: int,
        max_candidate_generations: int,
        checkpoint_callback: Optional[Callable[[int], None]] = None,
        retry_times: int = 3,
        result_callback: Optional[Callable[[SerializableResult], None]] = None,
    ) -> Tuple[Optional[Program], int, int]:
        """Run a sequential segment with an exact solution-attempt budget."""
        attempts_used = 0
        iteration = start_iteration

        while attempts_used < max_candidate_generations or getattr(self, "resume_iteration", None):
            resume = getattr(self, "resume_iteration", None)
            if self.shutdown_event.is_set() and resume is None:
                logger.info("Shutdown requested, stopping attempt-budget segment early")
                break
            remaining = max_candidate_generations - attempts_used
            if resume:
                allowed_retries = min(
                    resume["retry_limit"], resume["record"]["attempt_number"] + remaining
                )
                result = await self._run_iteration(
                    iteration, retry_times=allowed_retries, resume=resume
                )
                self.resume_iteration = None
            else:
                allowed_retries = min(retry_times, remaining)
                result = await self._run_iteration(iteration, retry_times=allowed_retries)
            if (
                result.attempts_used < 0
                or result.attempts_used > remaining
                or (result.attempts_used == 0 and not result.recovered)
            ):
                raise ValueError("Iteration attempts_used must be within its retry allowance")
            attempts_used += result.attempts_used
            if result_callback is not None:
                result_callback(result)
            self._process_iteration_result(result, iteration, checkpoint_callback)
            self._step({"event": "iteration_committed", "iteration": iteration})
            iteration += 1

        return self.database.get_best_program(), attempts_used, iteration

    # ------------------------------------------------------------------
    # Parallel loop (max_parallel_iterations > 1)
    # ------------------------------------------------------------------

    async def _run_discovery_parallel(
        self,
        start_iteration: int,
        max_iterations: int,
        checkpoint_callback: Optional[Callable[[int], None]] = None,
        post_process_result: Optional[bool] = True,
        retry_times: Optional[int] = 3,
        max_parallel: int = 4,
    ) -> Optional[Union[Program, SerializableResult]]:
        total_iterations = start_iteration + max_iterations
        sem = asyncio.Semaphore(max_parallel)
        pending: set = set()
        last_result: Optional[SerializableResult] = None

        logger.info(
            f"Parallel discovery: up to {max_parallel} iterations in flight "
            f"({start_iteration}..{total_iterations - 1})"
        )

        async def _bounded_iteration(iteration: int) -> Tuple[int, Optional[SerializableResult]]:
            """Run one iteration under the semaphore, then process its result.

            Result processing (database.add) happens here rather than being
            collected later so that subsequent iterations see the latest DB
            state as soon as the ``await`` inside ``_run_iteration`` yields.
            """
            async with sem:
                if self.shutdown_event.is_set():
                    return iteration, None
                try:
                    result = await self._run_iteration(iteration, retry_times=retry_times)
                except Exception as e:
                    logger.exception(f"Error in parallel iteration {iteration}: {e}")
                    return iteration, None

            # Process outside the semaphore — database.add() is sync and
            # completes atomically between await-points, so no lock needed.
            if result and not result.error and post_process_result:
                self._process_iteration_result(result, iteration, checkpoint_callback)
            elif result and result.error:
                logger.warning(f"Iteration {iteration} failed: {result.error}")

            return iteration, result

        for iteration in range(start_iteration, total_iterations):
            if self.shutdown_event.is_set():
                break

            task = asyncio.create_task(_bounded_iteration(iteration), name=f"iter_{iteration}")
            pending.add(task)
            task.add_done_callback(pending.discard)

            # When the pipeline is full, wait for at least one to finish
            # before scheduling more — this provides backpressure.
            if len(pending) >= max_parallel:
                done, pending = await asyncio.wait(
                    pending,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for t in done:
                    try:
                        _, res = t.result()
                        if res is not None:
                            last_result = res
                    except Exception as e:
                        logger.warning(
                            f"A task in parallel discovery failed with an exception: {e}"
                        )

        # Drain remaining tasks
        if pending:
            done, _ = await asyncio.wait(pending)
            for t in done:
                try:
                    _, res = t.result()
                    if res is not None:
                        last_result = res
                except Exception as e:
                    logger.warning(
                        f"A task in parallel discovery (drain) failed with an exception: {e}"
                    )

        if not post_process_result:
            return last_result

        return self._finalize_discovery()

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _finalize_discovery(self) -> Optional[Program]:
        if self.shutdown_event.is_set():
            logger.info(
                f"✅ Discovery process completed "
                f"(search strategy = {self.database.name}) - Shutdown requested"
            )
        else:
            logger.info(
                f"✅ Discovery process completed "
                f"(search strategy = {self.database.name}) - Maximum iterations reached"
            )
        return self.database.get_best_program()

    # ------------------------------------------------------------------
    # Single-iteration primitives (shared by all controllers)
    # ------------------------------------------------------------------

    @staticmethod
    def _restored_response(resume):
        saved = copy.deepcopy(resume.get("response"))
        if saved is None:
            return None
        if saved.get("usage"):
            saved["usage"] = LLMUsage(**saved["usage"])
        return LLMResponse(**saved)

    async def _run_from_scratch_iteration(self, iteration: int, resume=None) -> SerializableResult:
        """Generate the first candidate using the same task and response interface."""
        records = []

        def finish(**kwargs):
            if kwargs.get("error") and records:
                records[-1].setdefault("error", kwargs["error"])
                records[-1]["status"] = records[-1].get("status", "failed")
            return SerializableResult(
                **kwargs,
                attempts_used=sum(r["counts_as_generation"] for r in records),
                attempt_records=copy.deepcopy(records),
                recovered=resume is not None,
            )

        try:
            started = time.time()
            prompt = (
                copy.deepcopy(resume["record"]["prompt"])
                if resume
                else self.context_builder.build_prompt(current_program=None, context={})
            )
            if self.feedback_reader and not resume:
                self.feedback_reader.set_current_prompt(prompt["system"])
                feedback = self.feedback_reader.read()
                if feedback:
                    prompt = self.feedback_reader.apply_feedback(prompt)
                    if "messages" in prompt:
                        prompt["messages"][-1]["content"] = prompt["user"]
            record = {
                "attempt_id": str(uuid.uuid4()),
                "iteration": iteration,
                "attempt_number": 1,
                "parent_id": None,
                "context_ids": [],
                "prompt": copy.deepcopy(prompt),
                "counts_as_generation": True,
            }
            if resume:
                record = copy.deepcopy(resume["record"])
                record["counts_as_generation"] = False
            records.append(record)
            llm_started = time.time()
            if resume:
                response = self._restored_response(resume)
                if response is None:
                    record["status"] = "generation_unconfirmed"
                    return finish(
                        error="Previous generation has no confirmed saved response",
                        iteration=iteration,
                        prompt=prompt,
                    )
            else:
                if self.check_call_budget:
                    self.check_call_budget()
                self._step(
                    {
                        "event": "generation_pending",
                        "record": copy.deepcopy(record),
                        "previous_records": [],
                        "failed_attempts": [],
                        "retry_limit": 1,
                    }
                )
                response = await self._call_llm(
                    prompt["system"],
                    prompt["user"],
                    messages=prompt.get("messages"),
                    call_context={"attempt_id": record["attempt_id"], "iteration": iteration},
                )
            llm_time = time.time() - llm_started
            record.update(
                llm_response=response.text,
                response_id=response.response_id,
                usage=response.usage.to_dict() if response.usage else None,
            )
            if response.finish_reason not in (None, "stop"):
                record["status"] = "generation_error"
                return finish(
                    error=f"Generation ended with {response.finish_reason}",
                    iteration=iteration,
                    prompt=prompt,
                    llm_response=response.text,
                )
            solution = (
                response.text.strip()
                if getattr(self.context_builder, "complete_answer", False)
                else parse_full_rewrite(response.text, self.config.language)
            )
            if not solution or len(solution) > self.config.max_solution_length:
                record["status"] = "parse_error"
                return finish(
                    error="Empty or over-length candidate",
                    iteration=iteration,
                    prompt=prompt,
                    llm_response=response.text,
                )
            candidate_id = record.get("candidate_id") or str(uuid.uuid4())
            record.update(candidate_id=candidate_id, solution=solution)
            self._step({"event": "candidate_ready", "record": copy.deepcopy(record)})
            eval_started = time.time()
            evaluated = await self.evaluate_candidate(solution, candidate_id)
            eval_time = time.time() - eval_started
            record.update(
                status=evaluated.status,
                metrics=evaluated.metrics,
                artifacts=evaluated.artifacts,
                evaluation_audit=evaluated.transient_artifacts,
            )
            child = Program(
                id=candidate_id,
                solution=solution,
                language=self.config.language,
                metrics=evaluated.metrics,
                iteration_found=iteration,
                metadata={
                    "changes": "Generated from scratch",
                    **self._private_evaluation_metadata(evaluated),
                },
                artifacts=evaluated.artifacts,
            )
            return finish(
                child_program_dict=child.to_dict(),
                error=evaluated.artifacts.get("error") if evaluated.status != "ok" else None,
                parent_id=None,
                other_context_ids=[],
                iteration_time=time.time() - started,
                llm_generation_time=llm_time,
                eval_time=eval_time,
                prompt=prompt,
                llm_response=response.text,
                iteration=iteration,
                rubric_transient=dict(evaluated.transient_artifacts) or None,
            )
        except Exception as exc:
            if not records:
                raise
            records[-1]["status"] = "failed"
            return finish(
                error=f"First candidate failed ({type(exc).__name__}): {exc}",
                iteration=iteration,
                prompt=records[-1]["prompt"],
                llm_response=records[-1].get("llm_response"),
            )

    async def _run_iteration(self, *args, **kwargs):
        if self.config.rubric.enabled or self.record_step is not None:
            async with self._operation_lock:
                result = await self._run_iteration_unlocked(*args, **kwargs)
                self._step({"event": "iteration_ready", "result": asdict(result)})
                return result
        return await self._run_iteration_unlocked(*args, **kwargs)

    async def _run_iteration_unlocked(
        self,
        iteration: int,
        retry_times: int = 1,
        *,
        parent=None,
        context_programs=None,
        resume=None,
    ) -> SerializableResult:
        """Generate/evaluate without adding; optionally use a fixed parent and context."""
        records = copy.deepcopy(resume["previous_records"]) if resume else []
        for previous in records:
            previous["counts_as_generation"] = False
        last_evaluation_status = next(
            (
                r.get("status")
                for r in reversed(records)
                if r.get("status") in ("ok", "invalid_candidate", "scoring_error")
            ),
            None,
        )
        official_failure_pending = (
            self.rubric_evaluator is None
            and self.record_step is not None
            and last_evaluation_status == "scoring_error"
        )

        def finish(**kwargs):
            if kwargs.get("error") and official_failure_pending:
                self.shutdown_event.set()
            if kwargs.get("error") and records:
                records[-1].setdefault("error", kwargs["error"])
                if records[-1].get("status") in (None, "generated"):
                    records[-1]["status"] = "failed"
            kwargs["attempts_used"] = sum(r["counts_as_generation"] for r in records)
            kwargs["recovered"] = resume is not None
            return SerializableResult(**kwargs, attempt_records=copy.deepcopy(records))

        try:
            if resume:
                saved_parent_id = resume["record"]["parent_id"]
                if parent is None:
                    parent = self.database.get(saved_parent_id) if saved_parent_id else None
                elif parent.id != saved_parent_id:
                    raise ValueError("Recovery parent does not match the saved generation")
                if context_programs is None:
                    context_programs = (
                        [self.database.get(pid) for pid in resume["record"]["context_ids"]]
                        if parent
                        else None
                    )
            if parent is None and context_programs is not None:
                raise ValueError("Explicit context requires an explicit parent")
            if parent is None and not self.database.programs:
                return await self._run_from_scratch_iteration(iteration, resume=resume)
            if parent is None:
                if context_programs is not None:
                    raise ValueError("Explicit context requires an explicit parent")
                raw_parent, raw_context_programs = self.database.sample(
                    num_context_programs=self.num_context_programs
                )
            else:
                raw_parent, raw_context_programs = parent, (
                    context_programs if context_programs is not None else []
                )

            # Normalize sample() result — databases may return plain or dict-wrapped
            if isinstance(raw_parent, dict):
                if len(raw_parent) != 1:
                    raise ValueError(
                        f"sample() must return exactly one parent, got {len(raw_parent)}"
                    )
                parent_info_key = list(raw_parent.keys())[0]
                parent = list(raw_parent.values())[0]
            else:
                parent_info_key = ""
                parent = raw_parent

            # Other context programs that are relevant
            if isinstance(raw_context_programs, dict):
                context_programs_dict = raw_context_programs
            else:
                context_programs_dict = {"": raw_context_programs}

            parent_info = (parent_info_key, parent.id)
            context_info = [
                (key, p.id) for key, programs in context_programs_dict.items() for p in programs
            ]
            context_program_ids = [
                p.id for programs in context_programs_dict.values() for p in programs
            ]

            logger.debug(
                f"Iteration {iteration}: parent {parent.id} ({parent_info_key}), "
                f"other_context_programs keys: {list(context_programs_dict.keys())}"
            )

            iteration_start = time.time()

            failed_attempts = copy.deepcopy(resume["failed_attempts"]) if resume else []
            child_solution, child_id, child_metrics, llm_response, changes_summary = (
                None,
                None,
                None,
                None,
                None,
            )

            image_path = None  # set by image mode or evaluator
            eval_time = 0.0

            # Build prompt with parent and context programs
            first_retry = resume["record"]["attempt_number"] - 1 if resume else 0
            for retry in range(first_retry, retry_times):
                recovering = resume is not None and retry == first_retry
                prompt = (
                    copy.deepcopy(resume["record"]["prompt"])
                    if recovering
                    else self._build_prompt(
                        current_program=raw_parent,
                        context_programs=context_programs_dict,
                        failed_attempts=failed_attempts,
                    )
                )

                if failed_attempts:
                    logger.info(
                        f"Retry {retry + 1}/{retry_times}: rebuilding prompt with {len(failed_attempts)} failed attempt(s)"
                    )

                # Apply human feedback (append or replace mode)
                if self.feedback_reader and not recovering:
                    self.feedback_reader.set_current_prompt(prompt["system"])
                    feedback = self.feedback_reader.read()
                    if feedback:
                        prompt = self.feedback_reader.apply_feedback(prompt)
                        self.feedback_reader.log_usage(
                            iteration, feedback, self.feedback_reader.mode
                        )

                if "messages" in prompt:
                    prompt["messages"][-1]["content"] = prompt["user"]
                record = {
                    "attempt_id": str(uuid.uuid4()),
                    "iteration": iteration,
                    "attempt_number": retry + 1,
                    "parent_id": parent.id,
                    "parent_origin_id": parent.metadata.get("source_candidate_id", parent.id),
                    "context_ids": context_program_ids,
                    "prompt": copy.deepcopy(prompt),
                    "counts_as_generation": True,
                }
                if recovering:
                    record = copy.deepcopy(resume["record"])
                    record["counts_as_generation"] = False
                records.append(record)
                if not recovering:
                    if self.check_call_budget:
                        self.check_call_budget()
                    self._step(
                        {
                            "event": "generation_pending",
                            "record": copy.deepcopy(record),
                            "previous_records": copy.deepcopy(records[:-1]),
                            "failed_attempts": copy.deepcopy(failed_attempts),
                            "retry_limit": retry_times,
                        }
                    )
                try:
                    llm_generation_time = 0.0
                    llm_start = time.time()
                    if recovering:
                        result = self._restored_response(resume)
                        if result is None:
                            record["status"] = "generation_unconfirmed"
                            return finish(
                                error="Previous generation has no confirmed saved response",
                                iteration=iteration,
                                prompt=prompt,
                            )
                        llm_response = result.text
                    elif self.config.language == "image":
                        child_id = str(uuid.uuid4())
                        user_content = build_image_content(
                            prompt["user"], parent, context_programs_dict
                        )
                        result = await self._call_llm(
                            prompt["system"],
                            user_content,
                            image_output=True,
                            output_dir=self._get_image_output_dir(),
                            program_id=child_id,
                        )
                        llm_response = result.text or ""
                        image_path = result.image_path
                        if image_path:
                            child_solution = result.text or "(image generated)"
                            changes_summary = "Image generation"
                            parse_error = None
                        else:
                            child_solution = None
                            changes_summary = None
                            parse_error = "VLM did not generate an image"
                    else:
                        result = await self._call_llm(
                            prompt["system"],
                            prompt["user"],
                            messages=prompt.get("messages"),
                            call_context={
                                "attempt_id": record["attempt_id"],
                                "iteration": iteration,
                            },
                        )
                        llm_response = result.text
                    llm_generation_time = time.time() - llm_start
                    record.update(
                        status="generated",
                        llm_response=llm_response,
                        response_id=result.response_id,
                        usage=result.usage.to_dict() if result.usage else None,
                    )
                except Exception as e:
                    logger.error(f"LLM generation failed: {e}")
                    return finish(
                        error=f"LLM generation failed: {str(e)}",
                        iteration=iteration,
                        attempts_used=retry + 1,
                    )

                if self.config.language != "image":
                    # Text/code mode: parse LLM response
                    if llm_response is None:
                        return finish(
                            error="LLM returned None response",
                            iteration=iteration,
                            attempts_used=retry + 1,
                        )

                    child_solution, changes_summary, parse_error = self._parse_llm_response(
                        llm_response, parent.solution, iteration, retry + 1, retry_times
                    )

                    if child_solution and len(child_solution) > self.config.max_solution_length:
                        logger.warning(
                            "Generated solution exceeds maximum length (iteration=%s, attempt %s/%s): %s > %s",
                            iteration,
                            retry + 1,
                            retry_times,
                            len(child_solution),
                            self.config.max_solution_length,
                        )
                        parse_error = f"Generated solution exceeds maximum length ({len(child_solution)} > {self.config.max_solution_length})"
                        child_solution = None

                if result.finish_reason not in (None, "stop"):
                    parse_error = f"Generation ended with {result.finish_reason}"
                    child_solution = None
                if parse_error:
                    record.update(status="parse_error", error=parse_error)
                    failed_attempts.append(
                        {
                            "solution": child_solution or "",
                            "llm_response": llm_response,
                            "metrics": {},
                            "metadata": {
                                "error": parse_error,
                                "attempt_number": retry + 1,
                            },
                        }
                    )
                    if retry < retry_times - 1:
                        continue
                    logger.error(
                        "All %s retry attempts failed due to parse/validation error: %s",
                        retry_times,
                        parse_error,
                    )
                    return finish(
                        error=f"{parse_error} (after {retry_times} attempts)",
                        iteration=iteration,
                        prompt=prompt,
                        llm_response=llm_response,
                        attempts_used=retry_times,
                    )

                if self.config.language != "image":
                    child_id = record.get("candidate_id") or str(uuid.uuid4())

                record.update(
                    candidate_id=child_id, solution=child_solution, changes=changes_summary
                )
                self._step({"event": "candidate_ready", "record": copy.deepcopy(record)})
                eval_input = image_path if self.config.language == "image" else child_solution
                eval_start = time.time()
                child_eval_result = await self.evaluate_candidate(
                    eval_input, child_id, new_candidate=True
                )
                eval_time = time.time() - eval_start
                if self.rubric_evaluator is None and self.record_step is not None:
                    official_failure_pending = not child_eval_result.official_score_available
                child_metrics = child_eval_result.metrics
                record.update(
                    status=child_eval_result.status,
                    metrics=child_metrics,
                    artifacts=child_eval_result.artifacts,
                    evaluation_audit=child_eval_result.transient_artifacts,
                )
                # Extract image_path from evaluator metrics (non-image mode fallback)
                rubric_metadata = self._private_evaluation_metadata(child_eval_result)
                if not image_path:
                    image_path = (
                        child_metrics.pop("image_path", None)
                        if isinstance(child_metrics.get("image_path"), str)
                        else None
                    )

                child_artifacts = child_eval_result.artifacts or {}
                if (
                    child_metrics.get("validity") in (0, -1)
                    or (
                        child_metrics.get("timeout") is True
                        and child_metrics.get("validity") is None
                    )
                    or (
                        child_metrics.get("combined_score") == 0
                        and (child_metrics.get("error") is not None or "error" in child_artifacts)
                    )
                ):
                    error_msg = (
                        (
                            child_metrics.get("error")
                            if isinstance(child_metrics.get("error"), str)
                            else None
                        )
                        or child_artifacts.get("error")
                        or child_metrics.get("error_message")
                        or "Evaluation failed (validity=0)"
                    )

                    logger.warning(
                        "Evaluation failed (attempt %s/%s): validity=%s, error=%s",
                        retry + 1,
                        retry_times,
                        child_metrics.get("validity"),
                        error_msg,
                    )
                    logger.debug(
                        "Failed solution (attempt %s/%s):\n%s",
                        retry + 1,
                        retry_times,
                        child_solution,
                    )

                    failed_attempts.append(
                        {
                            "solution": child_solution,
                            "metrics": child_metrics,
                            "metadata": {
                                "changes": changes_summary,
                                "parent_metrics": copy.deepcopy(parent.metrics),
                                "parent_rubric_id": parent.metadata.get("rubric_id"),
                                "error": error_msg,
                                "attempt_number": retry + 1,
                            },
                        }
                    )

                    if retry < retry_times - 1:
                        continue
                    logger.error(
                        "All %s retry attempts failed. Final error: %s", retry_times, error_msg
                    )
                    iteration_time = time.time() - iteration_start
                    failed_extra = {"failed_attempts": failed_attempts}
                    failed_extra.update(rubric_metadata)
                    if image_path:
                        failed_extra["image_path"] = image_path
                    failed_child_program = self._create_child_program(
                        child_id=child_id,
                        child_solution=child_solution,
                        parent=parent,
                        context_program_ids=context_program_ids,
                        parent_info=parent_info,
                        context_info=context_info,
                        child_metrics=child_metrics or {},
                        iteration=iteration,
                        changes_summary=changes_summary,
                        extra_metadata=failed_extra,
                        artifacts=child_eval_result.artifacts,
                    )
                    return finish(
                        error=f"Evaluator failed after {retry_times} attempts: {error_msg}",
                        iteration=iteration,
                        child_program_dict=failed_child_program.to_dict(),
                        parent_id=parent.id,
                        other_context_ids=context_program_ids,
                        iteration_time=iteration_time,
                        llm_generation_time=llm_generation_time,
                        eval_time=eval_time,
                        prompt=prompt,
                        llm_response=llm_response,
                        attempts_used=retry_times,
                        rubric_transient=dict(child_eval_result.transient_artifacts) or None,
                    )
                break

            extra_meta = dict(rubric_metadata)
            if image_path:
                extra_meta["image_path"] = image_path
            child_program = self._create_child_program(
                child_id=child_id,
                child_solution=child_solution,
                parent=parent,
                context_program_ids=context_program_ids,
                parent_info=parent_info,
                context_info=context_info,
                child_metrics=child_metrics,
                iteration=iteration,
                changes_summary=changes_summary,
                extra_metadata=extra_meta if extra_meta else None,
                artifacts=child_eval_result.artifacts,
            )
            iteration_time = time.time() - iteration_start

            return finish(
                child_program_dict=child_program.to_dict(),
                error=(
                    child_eval_result.artifacts.get("error")
                    if child_eval_result.status != "ok"
                    else None
                ),
                parent_id=parent.id,
                other_context_ids=context_program_ids,
                iteration_time=iteration_time,
                llm_generation_time=llm_generation_time,
                eval_time=eval_time,
                prompt=prompt,
                llm_response=llm_response,
                iteration=iteration,
                attempts_used=retry + 1,
                rubric_transient=dict(child_eval_result.transient_artifacts) or None,
            )
        except Exception as e:
            if not records:
                raise
            logger.error("Iteration %s failed (%s)", iteration, type(e).__name__)
            return finish(
                error=str(e),
                iteration=iteration,
                prompt=records[-1]["prompt"],
                llm_response=records[-1].get("llm_response"),
            )

    # ------------------------------------------------------------------
    # Prompt / parsing / program creation helpers
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        current_program: Union[Program, Dict[str, Program]],
        context_programs: Union[List[Program], Dict[str, List[Program]]],
        failed_attempts: list,
    ) -> Dict[str, str]:
        """Build the prompt for LLM generation."""
        parent = (
            list(current_program.values())[0]
            if isinstance(current_program, dict)
            else current_program
        )
        db_stats = self._prompt_context.get("db_stats") or self.database.get_statistics()

        # Build context with parent program and any other relevant information
        context = {
            "program_metrics": parent.metrics,
            "other_context_programs": context_programs,
            "previous_programs": db_stats.get("previous_programs", []),
            "db_stats": db_stats,
            "rubric_id": (
                self.rubric_evaluator.definition.identifier if self.rubric_evaluator else None
            ),
        }
        for k, v in self._prompt_context.items():
            if k not in context:
                context[k] = v

        if failed_attempts:
            context["errors"] = failed_attempts

        return self.context_builder.build_prompt(current_program=current_program, context=context)

    def _parse_llm_response(
        self,
        llm_response: str,
        parent_solution: str,
        iteration: int,
        attempt: int,
        retry_times: int,
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """
        Parse LLM response to extract child solution.

        Returns:
            Tuple of (child_solution, changes_summary, parse_error)
        """
        if getattr(self.context_builder, "complete_answer", False):
            answer = llm_response.strip()
            return (answer, "Full answer", None) if answer else (None, None, "Empty answer")
        if self.config.diff_based_generation:
            diff_blocks = extract_diffs(llm_response)
            if not diff_blocks:
                preview = llm_response[:2000] + (
                    "\n... (truncated) ..." if len(llm_response) > 2000 else ""
                )
                logger.warning(
                    "No valid diffs found in LLM response (iteration=%s, attempt %s/%s). "
                    "Expected SEARCH/REPLACE blocks. Preview:\n%s",
                    iteration,
                    attempt,
                    retry_times,
                    preview,
                )
                return None, None, "No valid diffs found in response"

            child_solution = apply_diff(parent_solution, llm_response)
            changes_summary = format_diff_summary(diff_blocks)

            if child_solution == parent_solution:
                logger.warning(
                    "Diff blocks found but none matched parent solution (iteration=%s, attempt %s/%s).",
                    iteration,
                    attempt,
                    retry_times,
                )
                return (
                    None,
                    None,
                    "Diff SEARCH blocks did not match parent solution - no changes applied",
                )

            return child_solution, changes_summary, None
        else:
            new_solution = parse_full_rewrite(llm_response, self.config.language)
            if not new_solution:
                logger.warning(
                    "No valid solution found in LLM response (iteration=%s, attempt %s/%s).",
                    iteration,
                    attempt,
                    retry_times,
                )
                return None, None, "No valid solution found in response"
            return new_solution, "Full rewrite", None

    def _create_child_program(
        self,
        child_id: str,
        child_solution: str,
        parent: Program,
        context_program_ids: list,
        parent_info: tuple,
        context_info: list,
        child_metrics: Dict[str, Any],
        iteration: int,
        changes_summary: Optional[str],
        extra_metadata: Optional[Dict[str, Any]] = None,
        artifacts: Optional[Dict[str, Any]] = None,
    ) -> Program:
        """Create a child program with the given attributes."""
        metadata = {
            "changes": changes_summary,
            "parent_metrics": copy.deepcopy(parent.metrics),
            "parent_rubric_id": parent.metadata.get("rubric_id"),
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        return Program(
            id=child_id,
            solution=child_solution,
            language=self.config.language,
            parent_id=parent.id,
            other_context_ids=context_program_ids,
            parent_info=parent_info,
            context_info=context_info,
            metrics=child_metrics,
            iteration_found=iteration,
            metadata=metadata,
            artifacts=artifacts or {},
        )

    # ------------------------------------------------------------------
    # Post-processing
    # ------------------------------------------------------------------

    async def postprocess_result(
        self, result: SerializableResult, iteration_number: int, verbose: bool = True
    ):
        """
        Process the iteration result and return the best program from the database.

        Used by co-evolution where evaluation can be delayed.
        """
        self._process_iteration_result(
            result, iteration_number, checkpoint_callback=None, verbose=verbose
        )
        return self.database.get_best_program()

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _get_image_output_dir(self) -> str:
        """Return the directory for saving VLM-generated images."""
        base = self.output_dir or "."
        d = os.path.join(base, "generated_images")
        os.makedirs(d, exist_ok=True)
        return d

    def request_shutdown(self) -> None:
        """Request graceful shutdown"""
        logger.info("Graceful shutdown requested...")
        self.shutdown_event.set()

    def _process_iteration_result(
        self,
        result: Any,
        iteration: int,
        checkpoint_callback: Optional[Callable[[int], None]] = None,
        verbose: bool = True,
    ) -> None:
        """
        Process the result from a single iteration.

        Args:
            result: The iteration result to process.
            iteration: Current iteration number.
            checkpoint_callback: Optional callback for checkpoint intervals.
            verbose: If True, log progress and metrics; if False, suppress logging.
        """
        if result.error:
            if verbose:
                logger.warning(f"Iteration {iteration} failed: {result.error}")
            return

        program_class = getattr(self.database, "_program_class", Program)
        child_program = program_class(**result.child_program_dict)

        if (
            self.rubric_evaluator is not None
            and child_program.metadata.get("rubric_id")
            != self.rubric_evaluator.definition.identifier
        ):
            raise ValueError("Cannot add a candidate scored under another rubric")
        self.database.add(child_program, iteration=iteration)

        # Fire monitor callback (live dashboard)
        if self.monitor_callback:
            try:
                self.monitor_callback(child_program, iteration)
            except Exception:
                logger.debug("Monitor callback error", exc_info=True)

        if result.prompt:
            self.database.log_prompt(
                template_key=(
                    "full_rewrite_user_message"
                    if not self.config.diff_based_generation
                    else "diff_user_message"
                ),
                program_id=child_program.id,
                prompt=result.prompt,
                responses=[result.llm_response] if result.llm_response else [],
            )

        if verbose:
            logger.info(
                f"Iteration {iteration}: "
                f"Program {child_program.id} "
                f"(parent: {result.parent_id}) "
                f"completed in {result.iteration_time:.2f}s"
                f" (llm: {result.llm_generation_time:.2f}s,"
                f" eval: {result.eval_time:.2f}s)"
            )

        if iteration > 0 and iteration % self.config.checkpoint_interval == 0:
            if verbose:
                logger.info(f"[CHECKPOINT] Checkpoint interval reached at iteration {iteration}")

            self.database.log_status()
            if checkpoint_callback:
                checkpoint_callback(iteration)

        if child_program.metrics:
            if verbose:
                metrics_str = ", ".join(
                    f"{k}={v:.4f}" if isinstance(v, (int, float)) else f"{k}={v}"
                    for k, v in child_program.metrics.items()
                )
                logger.info(f"Metrics: {metrics_str}")

            if not hasattr(self, "_warned_about_combined_score"):
                self._warned_about_combined_score = False

            if (
                "combined_score" not in child_program.metrics
                and not self._warned_about_combined_score
            ):
                if verbose:
                    logger.warning(
                        "⚠️  No 'combined_score' metric found in evaluation results. "
                        "Using 0.0 for discovery process guidance. "
                        "For better solution discovery results, please modify your evaluator to return a 'combined_score' "
                        "metric that properly weights different aspects of program performance."
                    )
                self._warned_about_combined_score = True

        if self.database.best_program_id == child_program.id and verbose:
            logger.info(f"🌟 New best solution found at iteration {iteration}")
