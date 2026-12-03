import asyncio
import copy
import hashlib
import inspect
import json
import logging
import os
import shutil
import signal
import sys
import tempfile
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Optional

from skydiscover.config import Config, build_output_dir, load_config
from skydiscover.evaluation import EvaluationResult, RubricDefinition
from skydiscover.evaluation.rubric import (
    _LLM_SYSTEM_MESSAGE,
    PROTOCOL_VERSION,
    _hash,
)
from skydiscover.search.base_database import Program
from skydiscover.search.default_discovery_controller import (
    DiscoveryController,
    DiscoveryControllerInput,
)
from skydiscover.search.registry import create_database, get_program
from skydiscover.search.route import get_discovery_controller
from skydiscover.search.utils.checkpoint_manager import (
    StateJournal,
    read_state_file,
    write_state_file,
)
from skydiscover.search.utils.discovery_utils import SerializableResult
from skydiscover.search.utils.logging_utils import setup_search_logging
from skydiscover.utils.code_utils import extract_solution_language
from skydiscover.utils.metrics import format_metrics, get_score

logger = logging.getLogger(__name__)


class Runner:
    """Top-level entry point for a discovery run.

    Loads config, creates the database and discovery controller, runs the
    search loop, and saves checkpoints + best program.

    Args:
        initial_program_path: path to the starting solution file.
        evaluation_file: path to the user's evaluator script (must define evaluate()).
        config_path: optional YAML config file (ignored if config is provided).
        config: optional pre-built Config object (takes priority over config_path).
        output_dir: where to write logs, checkpoints, and best program.
            Auto-generated from search type + problem name if omitted.
    """

    def __init__(
        self,
        evaluation_file: str,
        initial_program_path: Optional[str] = None,
        config_path: Optional[str] = None,
        config: Optional[Config] = None,
        output_dir: Optional[str] = None,
        evaluator_env_vars: Optional[dict[str, str]] = None,
        diagnostic_evaluator: Optional[Any] = None,
        record_call: Optional[Callable[[dict], None]] = None,
        record_attempt: Optional[Callable[[dict], None]] = None,
        initial_solution: Optional[str] = None,
        durable: bool = False,
        official_evaluator: Optional[Any] = None,
        check_call_budget: Optional[Callable[[], None]] = None,
    ):
        self.config = config if config is not None else load_config(config_path)
        self.name = self.config.search.type
        self._durable = self.config.rubric.enabled or durable
        self.official_evaluator = official_evaluator
        self.output_dir = output_dir or build_output_dir(
            self.name, initial_program_path or "scratch"
        )
        os.makedirs(self.output_dir, exist_ok=True)
        self._setup_logging()

        # Load the initial program (can be optional)
        self.initial_program_path = initial_program_path
        if initial_solution is not None and initial_program_path is not None:
            raise ValueError("Specify an initial solution or path, not both")
        self.initial_program_solution = (
            initial_solution
            if initial_solution is not None
            else self._load_initial_program() if initial_program_path else None
        )
        if self.initial_program_solution and not self.config.language:
            self.config.language = extract_solution_language(self.initial_program_solution)
        if not self.config.language:
            self.config.language = "python"

        # Set the file extension
        ext = (
            os.path.splitext(initial_program_path)[1]
            if initial_program_path
            else self.config.file_suffix
        )
        ext = ext or ".py"
        self.file_extension = ext if ext.startswith(".") else f".{ext}"
        if self.config.file_suffix == ".py":
            self.config.file_suffix = self.file_extension

        # Create the database
        self.database = create_database(self.config.search.type, self.config.search.database)
        self.database.language = self.config.language or "python"
        self.evaluation_file = evaluation_file
        self.evaluator_env_vars = dict(evaluator_env_vars or {})
        self.diagnostic_evaluator = diagnostic_evaluator
        self.record_call = record_call
        self.check_call_budget = check_call_budget
        self.record_attempt = record_attempt
        self.next_iteration = 0
        self.generation_attempts_used = 0
        self._closed = False
        self.run_id = str(uuid.uuid4())
        self.phase = "solution_search"
        self.branch_origin = None
        self.call_records = {}
        self.attempt_records = {}
        self.pending_iteration = None
        self.pending_seed = None
        self.last_checkpoint = None
        self._restoring = False
        self._progress_journal = None
        self._search_active = False
        self._operation_active = False
        self._active_signature = None
        package = Path(__file__).resolve().parent
        self._implementation = {
            name: hashlib.sha256((package / name).read_bytes()).hexdigest()
            for name in (
                "runner.py",
                "evaluation/rubric.py",
                "search/default_discovery_controller.py",
                "search/openevolve_native/database.py",
                "search/utils/checkpoint_manager.py",
                "search/utils/discovery_utils.py",
                "context_builder/default/builder.py",
                "llm/base.py",
                "llm/openai.py",
            )
        }

        # Initialize the discovery controller
        self.discovery_controller: Optional[DiscoveryController] = None

        logger.info(f"Runner ready: search={self.name}, program={self.initial_program_path}")

    @property
    def initial_score(self) -> Optional[float]:
        """Score of the seed program, or None if unavailable."""
        if not self.database or not self.database.programs or not self.initial_program_solution:
            return None

        seed_solution = self.initial_program_solution
        seed_prog = None
        for prog in self.database.programs.values():
            if prog.solution == seed_solution:
                seed_prog = prog
                break
        if seed_prog is None:
            for prog in self.database.programs.values():
                if prog.iteration_found == 0:
                    seed_prog = prog
                    break

        if seed_prog and seed_prog.metrics:
            return get_score(seed_prog.metrics)
        return None

    async def run(
        self,
        iterations: Optional[int] = None,
        checkpoint_path: Optional[str] = None,
    ) -> Optional[Program]:
        """Entrypoint for the discovery process.

        Args:
            iterations: max iterations (uses config.max_iterations if None).
            checkpoint_path: resume from this checkpoint directory if provided.

        Returns:
            Best Program found, or None if no valid programs were produced.
        """
        max_iterations = iterations if iterations is not None else self.config.max_iterations
        if self._durable:
            try:
                await self.initialize(checkpoint_path)
                best, _, _ = await self.run_attempts(max_iterations)
                return best
            finally:
                self.close()

        discovery_start = await self.initialize(checkpoint_path)

        # Start the monitor
        monitor_server = None
        try:
            monitor_server = self._start_monitor(max_iterations)
            self._setup_human_feedback(monitor_server)
            self._setup_monitor_summary(monitor_server)
            self._push_existing_to_monitor()
            self._install_signal_handlers()

            self.database.log_status()

            def checkpoint_cb(iteration: int) -> None:
                self._sync_database()
                self._save_checkpoint(iteration)

            # MAIN LOOP: Run the discovery
            await self.discovery_controller.run_discovery(
                discovery_start,
                max_iterations,
                checkpoint_callback=checkpoint_cb,
            )

            self._sync_database()
            final_iteration = discovery_start + max_iterations - 1
            if final_iteration > 0:
                self._save_checkpoint(final_iteration)

            # Re-evaluate best program in test mode (authoritative score).
            best = self._get_best_program()
            if best and not self._durable:
                try:
                    test_result = await self.discovery_controller.evaluate_candidate(
                        best.solution, best.id, mode="test"
                    )
                    for k, v in test_result.metrics.items():
                        best.metrics[f"test_{k}"] = v
                    logger.info(
                        f"Test evaluation for best program: {format_metrics(test_result.metrics)}"
                    )
                    # Persist test metrics to disk so they survive the run.
                    self._save_best_program(best)
                except Exception as e:
                    logger.warning(f"Test-mode re-evaluation failed: {e}")

        finally:
            # Stop the monitor
            early_stopped = (
                self.discovery_controller is not None
                and self.discovery_controller.early_stopping_triggered
            )
            self.close()

            if monitor_server:
                try:
                    reason = "early_stopping" if early_stopped else "completed"
                    monitor_server.push_event({"type": "discovery_complete", "reason": reason})
                    time.sleep(0.5)
                    monitor_server.stop()
                except Exception:
                    logger.debug("Failed to stop monitor server", exc_info=True)

        # Get the best program
        best_program = self._get_best_program()
        if best_program:
            status = "early stopping" if early_stopped else "completed"
            logger.info(f"Discovery {status}. Best: {format_metrics(best_program.metrics)}")
            self._save_best_program(best_program)
            return best_program

        logger.warning("No valid programs found")
        return None

    async def initialize(self, checkpoint_path: Optional[str] = None) -> int:
        """Initialize once; grading a supplied seed consumes no generation attempt."""
        if self._closed:
            raise RuntimeError("Runner is closed; create a new runner to resume")
        if self.discovery_controller is not None:
            if checkpoint_path:
                raise ValueError("Cannot restore into an initialized runner")
            if self._durable and self._signature() != self._active_signature:
                raise ValueError("Initialized task/scoring configuration changed")
            return self.next_iteration
        restored = None
        if checkpoint_path:
            if self._durable:
                path = Path(checkpoint_path)
                restored = self.read_progress(
                    path / "biscuit_state.json" if path.is_dir() else path
                )
                if restored.get("version") != 1:
                    raise ValueError(
                        "Unsupported checkpoint version"
                    )
            else:
                if not os.path.isdir(checkpoint_path):
                    raise ValueError("Checkpoint directory does not exist")
                self._load_checkpoint(checkpoint_path)
                self.next_iteration = self.database.last_iteration + 1
        else:
            self.next_iteration = self.database.last_iteration
        controller_input = DiscoveryControllerInput(
            config=self.config,
            evaluation_file=self.evaluation_file,
            database=self.database,
            file_suffix=self.config.file_suffix,
            output_dir=self.output_dir,
            evaluator_env_vars=self.evaluator_env_vars,
            diagnostic_evaluator=self.diagnostic_evaluator,
            record_call=self._on_call if self._durable else self.record_call,
            record_step=self._on_step if self._durable else None,
            active_rubric=(
                RubricDefinition.from_mapping(restored["active_rubric"])
                if restored and restored.get("active_rubric")
                else None
            ),
            official_evaluator=self.official_evaluator,
            check_call_budget=self.check_call_budget,
        )
        try:
            self.discovery_controller = get_discovery_controller(controller_input)
            if self._durable:
                if (
                    self.config.search.type != "openevolve_native"
                    or self.config.max_parallel_iterations != 1
                    or self.config.search.database.db_path
                    or self.config.language == "image"
                ):
                    raise ValueError(
                        "BISCUIT recovery uses sequential text/code openevolve_native and explicit checkpoint paths"
                    )
                self._active_signature = self._signature()
                if restored:
                    if (
                        self.progress_path.exists()
                        and Path(checkpoint_path).resolve() != self.progress_path.resolve()
                    ):
                        existing = self.read_progress(self.progress_path)
                        if _hash(existing) != _hash(restored):
                            raise ValueError(
                                "Output has different progress; resume progress.json or use a fresh output directory"
                            )
                    self._restore_state(restored)
                elif self.progress_path.exists():
                    raise ValueError(
                        "Output already has progress; use an explicit checkpoint or a fresh output"
                    )
            if not self.database.programs and self.initial_program_solution is not None:
                await self._add_initial_program(self.next_iteration)
                self.next_iteration += 1
            if self._durable:
                if self.pending_iteration and self.pending_iteration.get("result"):
                    result = SerializableResult(**self.pending_iteration["result"])
                    result.recovered = True
                    result.attempts_used = 0
                    for record in result.attempt_records:
                        record["counts_as_generation"] = False
                    self._process_recovered_result(result)
                elif self.pending_iteration:
                    self.discovery_controller.resume_iteration = copy.deepcopy(
                        self.pending_iteration
                    )
                self._save_progress()
        except Exception:
            self.close()
            raise
        return self.next_iteration

    async def run_attempts(self, max_candidate_generations: int, *, retry_times: int = 3):
        if (self.branch_origin or {}).get("conversion_status") == "preparing":
            raise ValueError("Complete the native paired-start conversion before search")
        if self._operation_active:
            raise RuntimeError("A runner operation is already active")
        self._operation_active = True
        try:
            return await self._run_attempt_segment(
                max_candidate_generations, retry_times=retry_times
            )
        finally:
            self._operation_active = False

    async def _run_attempt_segment(self, max_candidate_generations: int, *, retry_times: int = 3):
        """Run one bounded segment and retain the initialized controller for continuation.

        Returns (best program, consumed generation attempts, next iteration).
        The caller owns close(); this entry point never invokes an official final grader.
        """
        if type(max_candidate_generations) is not int or max_candidate_generations < 0:
            raise ValueError("Generation budget must be a nonnegative integer")
        if type(retry_times) is not int or retry_times < 1:
            raise ValueError("retry_times must be a positive integer")
        await self.initialize()

        def record_result(result):
            if not self._durable:
                self.generation_attempts_used += result.attempts_used
                self.next_iteration += 1
            if self.record_attempt:
                for record in result.attempt_records:
                    self.record_attempt(record)

        self._search_active = True
        try:
            best, used, next_iteration = await self.discovery_controller.run_discovery_by_attempts(
                self.next_iteration,
                max_candidate_generations,
                retry_times=retry_times,
                result_callback=record_result,
            )
        finally:
            self._search_active = False
        self.next_iteration = next_iteration
        self._sync_database()
        if used:
            self._save_checkpoint(next_iteration - 1)
        if best:
            self._save_best_program(best)
        return best, used, next_iteration

    @property
    def progress_path(self):
        return Path(self.output_dir) / "progress.json"

    @property
    def unconfirmed_calls(self):
        return [
            copy.deepcopy(record["started"])
            for record in self.call_records.values()
            if "started" in record and "finished" not in record
        ]

    def _unsettled_fork_calls(self):
        """Keep unknown requests in the audit after their search outcome is settled."""
        scorer = getattr(self.discovery_controller, "rubric_evaluator", None)
        unsettled = []
        for call in self.unconfirmed_calls:
            record = self.call_records[call["call_id"]]
            key = call.get("cache_key")
            result = scorer.cache.get(key) if scorer is not None else None
            previous = (
                result.transient_artifacts.get("rubric_scoring", {}).get("previous_calls", [])
                if result is not None else []
            )
            settled = (
                record.get("disposition") == "unconfirmed_counted"
                and call.get("role") == "rubric_score"
                and result is not None
                and result.status == "ok"
                and key not in scorer.progress
                and any(
                    item.get("call_id") == call["call_id"]
                    and item.get("status") == "unconfirmed"
                    for item in previous
                )
            )
            if not settled and record.get("disposition") == "unconfirmed_counted":
                attempt_id = (call.get("context") or {}).get("attempt_id")
                attempt = self.attempt_records.get(attempt_id, {})
                settled = (
                    call.get("role") == "solution_generation"
                    and attempt.get("status") == "generation_unconfirmed"
                    and attempt.get("counts_as_generation") is True
                    and attempt.get("candidate_id") is None
                )
            if not settled:
                unsettled.append(call)
        return unsettled

    def _signature(self):
        controller = self.discovery_controller
        diagnostic = controller.evaluator
        source = inspect.getsourcefile(type(diagnostic))
        identity = getattr(diagnostic, "cache_identity", None)
        if identity is None:
            identity = {
                "class": f"{type(diagnostic).__module__}.{type(diagnostic).__qualname__}",
                "source_sha256": (
                    hashlib.sha256(Path(source).read_bytes()).hexdigest()
                    if source and Path(source).is_file()
                    else None
                ),
                "fixture_sha256": getattr(diagnostic, "fixture_sha256", None),
            }

        def models(values):
            return [
                {
                    key: getattr(model, key, None)
                    for key in (
                        "name",
                        "api_base",
                        "weight",
                        "temperature",
                        "top_p",
                        "max_tokens",
                        "reasoning_effort",
                        "timeout",
                        "retries",
                        "single_request",
                    )
                }
                for model in values
            ]

        return _hash(
            {
                "search": asdict(self.config.search),
                "language": self.config.language,
                "file_suffix": self.config.file_suffix,
                "diff": self.config.diff_based_generation,
                "max_solution_length": self.config.max_solution_length,
                "task": asdict(self.config.context_builder),
                "templates": controller.context_builder.template_manager.templates,
                "generator": models(self.config.llm.models),
                "rubric_enabled": self.config.rubric.enabled,
                "scorer": (
                    controller.rubric_evaluator._model_settings()
                    if controller.rubric_evaluator
                    else None
                ),
                "scoring_task_override": copy.deepcopy(self.config.rubric.task_statement),
                "scoring_options": [
                    self.config.rubric.max_tokens,
                    self.config.rubric.max_attempts,
                    self.config.rubric.reasoning_effort,
                    self.config.rubric.score_repeats,
                    self.config.rubric.candidate_scoring_failure_policy,
                ],
                "diagnostic": identity,
                "diagnostic_timeout": self.config.evaluator.timeout,
                "protocol": PROTOCOL_VERSION,
                "scorer_prompt": _LLM_SYSTEM_MESSAGE,
            }
        )

    def _state(self, database=None, scorer=None, committed_update=False):
        controller = self.discovery_controller
        database = database if database is not None else controller.database
        scorer = scorer if scorer is not None else controller.rubric_evaluator
        versions = copy.deepcopy(controller.rubric_versions)
        if scorer is not None:
            versions[scorer.definition.identifier] = scorer.definition.to_dict()
        update = copy.deepcopy(controller.rubric_update)
        if committed_update and update:
            update["status"] = "committed"
        pools = {}
        for name in ("llms", "evaluator_llms", "guide_llms", "rubric_scorer_llms"):
            pool = getattr(controller, name, None)
            if pool is not None and hasattr(pool, "random_state"):
                pools[name] = pool.random_state.getstate()
        return {
            "version": 1,
            "journal_sequence": self._progress_journal.sequence if self._progress_journal else 0,
            "implementation": dict(self._implementation),
            "signature": self._signature(),
            "run_id": self.run_id,
            "phase": self.phase,
            "branch_origin": self.branch_origin,
            "database": database.export_state(),
            "rubric_enabled": self.config.rubric.enabled,
            "native_measurement_epoch": getattr(controller.evaluator, "measurement_epoch", None),
            "active_rubric": scorer.definition.to_dict() if scorer else None,
            "rubric_id": scorer.definition.identifier if scorer else None,
            "rubric_versions": versions,
            "rubric_update": update,
            "scorer": scorer.state_dict() if scorer else None,
            "diagnostic_cache": {
                key: asdict(value) for key, value in controller.diagnostic_cache.items()
            },
            "generation_attempts_used": self.generation_attempts_used,
            "next_iteration": self.next_iteration,
            "pending_iteration": copy.deepcopy(self.pending_iteration),
            "pending_seed": copy.deepcopy(self.pending_seed),
            "initial_solution": self.initial_program_solution,
            "calls": copy.deepcopy(self.call_records),
            "attempts": copy.deepcopy(self.attempt_records),
            "pool_random_states": pools,
            "shutdown": False if committed_update else controller.shutdown_event.is_set(),
        }

    @staticmethod
    def read_progress(path):
        """Read the latest durable state, including post-snapshot request records."""
        state = read_state_file(path)
        journal = StateJournal(
            path, _hash([state["run_id"], state["signature"]]), state.get("journal_sequence", 0)
        )
        return journal.replay(state)

    def _save_progress(self):
        if self._restoring or self.discovery_controller is None:
            return
        if self._active_signature is not None and self._signature() != self._active_signature:
            raise ValueError("Initialized task/scoring configuration changed")
        write_state_file(self.progress_path, self._state())
        if self._progress_journal is not None:
            self._progress_journal.compact()

    def _on_call(self, event):
        event = {**copy.deepcopy(event), "run_id": self.run_id, "phase": self.phase}
        self.call_records.setdefault(event["call_id"], {})[event["event"]] = event
        if (
            event["role"] == "solution_generation"
            and event["event"] == "finished"
            and self.pending_iteration
        ):
            if (
                event.get("context", {}).get("attempt_id")
                == self.pending_iteration["record"]["attempt_id"]
            ):
                self.pending_iteration["response"] = copy.deepcopy(event.get("response"))
        if self._active_signature is not None and self._signature() != self._active_signature:
            raise ValueError("Initialized task/scoring configuration changed")
        if not self.progress_path.exists():
            self._save_progress()
        if self._progress_journal is None:
            self._progress_journal = StateJournal(
                self.progress_path, _hash([self.run_id, self._signature()])
            )
        controller = self.discovery_controller
        updates = [
            (["calls", event["call_id"]], self.call_records[event["call_id"]]),
            (["pending_iteration"], self.pending_iteration),
            (["rubric_update"], controller.rubric_update),
            (["rubric_versions"], controller.rubric_versions),
            (
                ["pool_random_states"],
                {
                    name: getattr(controller, name).random_state.getstate()
                    for name in ("llms", "evaluator_llms", "guide_llms", "rubric_scorer_llms")
                    if getattr(controller, name, None) is not None
                    and hasattr(getattr(controller, name), "random_state")
                },
            ),
        ]
        scorer = controller.rubric_evaluator
        key = event.get("cache_key")
        if scorer is not None and key in scorer.progress:
            updates.append((["scorer", "progress", key], scorer.progress[key]))
        self._progress_journal.append(updates)
        if self.record_call:
            self.record_call(event)

    def _remember_attempt(self, record):
        key = record.get("attempt_id") or "seed:" + record["candidate_id"]
        previous = self.attempt_records.get(key, {})
        value = {
            **previous,
            "run_id": previous.get("run_id", self.run_id),
            "phase": previous.get("phase", self.phase),
            **copy.deepcopy(record),
        }
        if previous.get("counts_as_generation") and not record.get("counts_as_generation"):
            value["counts_as_generation"] = True
            value["recovered"] = True
        self.attempt_records[key] = value

    def _on_step(self, event):
        event = copy.deepcopy(event)
        kind = event.pop("event")
        if kind != "diagnostic_completed" and not self._search_active:
            return
        if kind == "generation_pending":
            self._remember_attempt(event["record"])
            self.pending_iteration = event
            self.generation_attempts_used += 1
        elif kind == "candidate_ready":
            self._remember_attempt(event["record"])
            if self.pending_iteration:
                self.pending_iteration["record"] = event["record"]
        elif kind == "iteration_ready":
            for record in event["result"]["attempt_records"]:
                self._remember_attempt(record)
            if self.pending_iteration:
                self.pending_iteration["result"] = event["result"]
        elif kind == "iteration_committed":
            self.pending_iteration = None
            self.next_iteration = event["iteration"] + 1
            self._sync_database()
        self._save_progress()

    def _restore_state(self, state):
        if state.get("implementation") != self._implementation:
            raise ValueError("Checkpoint implementation version mismatch")
        if state["signature"] != self._signature():
            raise ValueError("Checkpoint task/model/scorer/diagnostic configuration mismatch")
        controller = self.discovery_controller
        if state.get("rubric_enabled", True) != self.config.rubric.enabled:
            raise ValueError("Cannot mix native gold and rubric checkpoints")
        if (
            controller.rubric_evaluator is not None
            and state["rubric_id"] != controller.rubric_evaluator.definition.identifier
        ):
            raise ValueError("Checkpoint rubric identity mismatch")
        self._restoring = True
        self._progress_journal = StateJournal(
            self.progress_path,
            _hash([state["run_id"], state["signature"]]),
            state.get("journal_sequence", 0),
        )
        try:
            controller.database.restore_state(state["database"])
            for program in (
                controller.database.programs.values() if self.config.rubric.enabled else []
            ):
                if (
                    program.metadata.get("rubric_id") != state["rubric_id"]
                    or "diagnostic_evidence" not in program.artifacts
                ):
                    raise ValueError("Checkpoint has mixed rubric versions or missing evidence")
                score = program.metrics.get("combined_score")
                if type(score) not in (int, float) or not 0 <= score <= 1:
                    raise ValueError("Checkpoint has an invalid rubric score")
            if controller.rubric_evaluator is not None:
                controller.rubric_evaluator.load_state_dict(state["scorer"])
            controller.diagnostic_cache = {
                key: EvaluationResult(**value) for key, value in state["diagnostic_cache"].items()
            }
            controller.rubric_versions = copy.deepcopy(state["rubric_versions"])
            controller.rubric_update = copy.deepcopy(state["rubric_update"])
            self.run_id = state["run_id"]
            self.phase = state["phase"]
            if hasattr(controller.evaluator, "measurement_epoch"):
                controller.evaluator.measurement_epoch = (
                    state.get("native_measurement_epoch") or "online"
                )
            self.branch_origin = copy.deepcopy(state["branch_origin"])
            self.call_records = copy.deepcopy(state["calls"])
            self.attempt_records = copy.deepcopy(state["attempts"])
            for call in self.call_records.values():
                if "started" in call and "finished" not in call:
                    call["disposition"] = "unconfirmed_counted"
            self.generation_attempts_used = state["generation_attempts_used"]
            self.next_iteration = state["next_iteration"]
            self.pending_iteration = copy.deepcopy(state["pending_iteration"])
            self.pending_seed = copy.deepcopy(state["pending_seed"])
            self.initial_program_solution = state["initial_solution"]
            for name, rng in state["pool_random_states"].items():
                getattr(controller, name).random_state.setstate(controller.database._tuples(rng))
            if state["shutdown"] or (
                controller.rubric_update
                and controller.rubric_update["status"] in ("preparing", "failed")
            ):
                controller.shutdown_event.set()
            self._sync_database()
        finally:
            self._restoring = False

    def _process_recovered_result(self, result):
        child = result.child_program_dict
        if child is None or child["id"] not in self.database.programs:
            self.discovery_controller._process_iteration_result(result, result.iteration)
        if self.record_attempt:
            for record in result.attempt_records:
                self.record_attempt(record)
        self.pending_iteration = None
        self.next_iteration = result.iteration + 1
        self._sync_database()
        self._save_progress()

    def save_checkpoint(self, path=None):
        """Save a complete immutable bundle. Reusing an existing path is rejected."""
        if not self._durable or self.discovery_controller is None:
            raise ValueError("Initialize a durable runner before saving its full checkpoint")
        target = (
            Path(path)
            if path
            else Path(self.output_dir)
            / "checkpoints"
            / f"checkpoint_{self.next_iteration}_{uuid.uuid4().hex[:8]}"
        )
        if target.exists():
            raise ValueError("Checkpoint path already exists")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=".checkpoint-", dir=target.parent))
        try:
            self._sync_database()
            self.database.save(str(temporary), self.database.last_iteration)
            write_state_file(temporary / "biscuit_state.json", self._state())
            os.rename(temporary, target)
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
        self.last_checkpoint = str(target)
        return str(target)

    async def replace_rubric(self, definition, *, measurement_epoch=None, semaphore=None):
        if self._operation_active:
            raise RuntimeError("A runner operation is already active")
        self._operation_active = True
        try:
            return await self._replace_rubric(
                definition, measurement_epoch=measurement_epoch, semaphore=semaphore
            )
        finally:
            self._operation_active = False

    async def _replace_rubric(self, definition, *, measurement_epoch=None, semaphore=None):
        await self.initialize()
        if self.pending_iteration or self.pending_seed:
            raise ValueError("Complete pending candidate work before replacing the rubric")

        def persist(database, scorer):
            write_state_file(
                self.progress_path, self._state(database, scorer, committed_update=True)
            )

        try:
            return await self.discovery_controller.replace_rubric(
                definition,
                before_commit=persist,
                measurement_epoch=measurement_epoch,
                semaphore=semaphore,
            )
        except BaseException:
            self._save_progress()
            raise
        finally:
            self._sync_database()

    def keep_current_rubric(self):
        if self._operation_active:
            raise RuntimeError("A runner operation is already active")
        self.discovery_controller.keep_current_rubric()
        self._save_progress()

    async def fork(
        self,
        output_dir,
        *,
        diagnostic_evaluator,
        record_call=None,
        record_attempt=None,
        checkpoint_path=None,
    ):
        """Branch a settled checkpoint into independent mutable state and resources."""
        if (
            self._operation_active
            or (
                self.discovery_controller.rubric_update
                and self.discovery_controller.rubric_update["status"] in ("preparing", "failed")
            )
            or self.pending_iteration
            or self.pending_seed
            or any(
                "started" in call and "finished" not in call and not call.get("disposition")
                for call in self.call_records.values()
            )
        ):
            raise ValueError("Resolve pending work before forking")
        destination = Path(output_dir)
        if destination.resolve() == Path(self.output_dir).resolve() or (
            destination.exists() and any(destination.iterdir())
        ):
            raise ValueError("Fork output directory must be new or empty and independent")
        if diagnostic_evaluator is self.discovery_controller.evaluator:
            raise ValueError("Fork requires an independent diagnostic evaluator")
        checkpoint = checkpoint_path or self.save_checkpoint()
        branch = Runner(
            self.evaluation_file,
            config=copy.deepcopy(self.config),
            output_dir=output_dir,
            diagnostic_evaluator=diagnostic_evaluator,
            record_call=record_call,
            record_attempt=record_attempt,
            check_call_budget=self.check_call_budget,
        )
        try:
            await branch.initialize(checkpoint)
            branch.branch_origin = {
                "run_id": self.run_id,
                "checkpoint": checkpoint,
                "generation_attempts": branch.generation_attempts_used,
            }
            branch.run_id = str(uuid.uuid4())
            branch._save_progress()
        except BaseException:
            branch.close()
            raise
        return branch

    async def refresh_native_scores(self, *, measurement_epoch, semaphore=None):
        """BISCUIT oracle phase boundary: rescore a staged population atomically."""
        if self._operation_active:
            raise RuntimeError("A runner operation is already active")
        await self.initialize()
        if (
            self.config.rubric.enabled
            or not self._durable
            or self.pending_iteration
            or self.pending_seed
        ):
            raise ValueError("Native refresh requires a settled durable native runner")
        self._operation_active = True
        controller = self.discovery_controller
        try:
            async with controller._operation_lock:
                source = controller.database.export_state()
                staged = copy.deepcopy(controller.database)
                previous = {pid: p.metrics["combined_score"] for pid, p in staged.programs.items()}
                if hasattr(controller.evaluator, "measurement_epoch"):
                    controller.evaluator.measurement_epoch = str(measurement_epoch)
                programs = list(staged.programs.items())
                locks, completed = {}, {}

                async def measure(pid, program):
                    key = _hash(program.solution)
                    async with locks.setdefault(key, asyncio.Lock()):
                        if key in completed:
                            return copy.deepcopy(completed[key])
                        # The official text grader bounds its physical criterion requests.
                        if (
                            semaphore is None
                            or getattr(controller.evaluator, "request_semaphore", None) is not None
                            or getattr(controller.evaluator, "execution_semaphore", None)
                            is not None
                        ):
                            result = await controller.evaluate_candidate(
                                program.solution, pid, mode="train"
                            )
                        else:
                            async with semaphore:
                                result = await controller.evaluate_candidate(
                                    program.solution, pid, mode="train"
                                )
                        completed[key] = copy.deepcopy(result)
                        return result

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
                    if not result.official_score_available:
                        raise RuntimeError(f"Native refresh unavailable for {pid}")
                    program.metadata.setdefault("native_measurement_history", {})[
                        str(measurement_epoch)
                    ] = {
                        "previous_metrics": copy.deepcopy(program.metrics),
                        "metrics": copy.deepcopy(result.metrics),
                        "status": result.status,
                    }
                    program.metrics = copy.deepcopy(result.metrics)
                    program.artifacts = copy.deepcopy(result.artifacts)
                    # Old rubric evidence is historical provenance, not current feedback.
                    for key in ("rubric_id", "rubric_scoring", "parent_rubric_id"):
                        program.metadata.pop(key, None)
                for program in staged.programs.values():
                    parent = staged.programs.get(program.parent_id)
                    program.metadata["parent_metrics"] = (
                        copy.deepcopy(parent.metrics) if parent else {}
                    )
                staged.rebuild_score_indexes(previous)
                if controller.database.export_state() != source:
                    raise RuntimeError("Population changed during native refresh")
                old_origin = copy.deepcopy(self.branch_origin)
                if (self.branch_origin or {}).get("conversion_status") == "preparing":
                    self.branch_origin["conversion_status"] = "complete"
                try:
                    write_state_file(self.progress_path, self._state(database=staged))
                except BaseException:
                    self.branch_origin = old_origin
                    raise
                controller.database = staged
                controller._prompt_context = {}
                controller.shutdown_event.clear()
                self._sync_database()
        finally:
            self._operation_active = False

    async def fork_native(
        self,
        output_dir,
        *,
        config,
        official_evaluator,
        record_call=None,
        record_attempt=None,
        check_call_budget=None,
        semaphore=None,
    ):
        """Explicit BISCUIT paired-start conversion; never bypass restore guards."""
        await self.initialize()
        if (
            not self._durable
            or not self.config.rubric.enabled
            or config.rubric.enabled
            or self._operation_active
            or self.pending_iteration
            or self.pending_seed
            or self._unsettled_fork_calls()
            or (
                self.discovery_controller.rubric_update
                and self.discovery_controller.rubric_update["status"] in ("preparing", "failed")
            )
        ):
            raise ValueError("Native conversion requires a settled rubric source")
        destination = Path(output_dir)
        if destination.resolve() == Path(self.output_dir).resolve() or (
            destination.exists() and any(destination.iterdir())
        ):
            raise ValueError("Native fork requires a new independent output directory")
        source = self._state()
        branch = Runner(
            self.evaluation_file,
            config=copy.deepcopy(config),
            output_dir=str(destination),
            durable=True,
            official_evaluator=official_evaluator,
            record_call=record_call,
            record_attempt=record_attempt,
            check_call_budget=check_call_budget,
        )
        try:
            await branch.initialize()
            controller = branch.discovery_controller
            controller.database.restore_state(copy.deepcopy(source["database"]))
            branch.generation_attempts_used = source["generation_attempts_used"]
            branch.next_iteration = source["next_iteration"]
            branch.attempt_records = copy.deepcopy(source["attempts"])
            branch.initial_program_solution = source["initial_solution"]
            branch.branch_origin = {
                "conversion": "rubric_to_native",
                "conversion_status": "preparing",
                "source_run_id": self.run_id,
                "source_checkpoint_hash": _hash(source),
                "source_accounted_unconfirmed_calls": [
                    call["call_id"] for call in self.unconfirmed_calls
                ],
                "generation_attempts": self.generation_attempts_used,
            }
            for name, rng in source["pool_random_states"].items():
                pool = getattr(controller, name, None)
                if pool is not None and hasattr(pool, "random_state"):
                    pool.random_state.setstate(controller.database._tuples(rng))
            branch._sync_database()
            branch._save_progress()
            await branch.refresh_native_scores(
                measurement_epoch="paired_start", semaphore=semaphore
            )
            branch._save_progress()
        except BaseException:
            branch.close()
            raise
        return branch

    def close(self):
        """Release owned resources; repeated calls are safe."""
        if self.discovery_controller is not None:
            self.discovery_controller.close()
            self.discovery_controller = None
        elif self.diagnostic_evaluator is not None and hasattr(self.diagnostic_evaluator, "close"):
            self.diagnostic_evaluator.close()
        elif self.official_evaluator is not None and hasattr(self.official_evaluator, "close"):
            self.official_evaluator.close()
        self._closed = True

    # ------------------------------------------------------------------
    # Initial program
    # ------------------------------------------------------------------

    async def _add_initial_program(self, start_iteration: int) -> None:
        logger.info("Adding initial program to database")
        program_id = self.pending_seed["program_id"] if self.pending_seed else str(uuid.uuid4())
        if self._durable:
            self.pending_seed = {"program_id": program_id, "iteration": start_iteration}
            self._save_progress()

        initial_image_path = None
        if self.config.language == "image":
            logger.info("Generating initial image from seed text...")
            img_dir = os.path.join(self.output_dir, "generated_images")
            try:
                result = await self.discovery_controller.llms.generate(
                    system_message="Generate an image based on the following description. Also provide brief reasoning about your creative choices.",
                    messages=[{"role": "user", "content": self.initial_program_solution}],
                    image_output=True,
                    output_dir=img_dir,
                    program_id=program_id,
                )
                initial_image_path = result.image_path
                logger.info(f"Initial image: {initial_image_path}")
            except Exception as e:
                logger.warning(f"Failed to generate initial image: {e}")

        eval_input = (
            initial_image_path
            if self.config.language == "image" and initial_image_path
            else self.initial_program_solution
        )
        eval_result = await self.discovery_controller.evaluate_candidate(eval_input, program_id)
        seed_record = {
            "candidate_id": program_id,
            "iteration": start_iteration,
            "parent_id": None,
            "context_ids": [],
            "counts_as_generation": False,
            "kind": "supplied_seed",
            "solution": self.initial_program_solution,
            "status": eval_result.status,
            "metrics": eval_result.metrics,
            "artifacts": eval_result.artifacts,
            "evaluation_audit": eval_result.transient_artifacts,
        }
        if self._durable:
            self._remember_attempt(seed_record)
            self._save_progress()
        if self.record_attempt:
            self.record_attempt(seed_record)
        if (self.config.rubric.enabled and eval_result.status != "ok") or (
            self._durable and eval_result.status == "scoring_error"
        ):
            raise RuntimeError(f"Initial seed evaluation failed: {eval_result.status}")
        if self._durable:
            self.discovery_controller.shutdown_event.clear()
        metrics = eval_result.metrics

        if not initial_image_path and isinstance(metrics.get("image_path"), str):
            initial_image_path = metrics.pop("image_path")

        program = get_program(
            self.config, self.initial_program_solution, program_id, metrics, start_iteration
        )
        program.artifacts = eval_result.artifacts
        program.metadata.update(self.discovery_controller._private_evaluation_metadata(eval_result))

        if initial_image_path:
            program.metadata = program.metadata or {}
            program.metadata["image_path"] = initial_image_path

        self.database.add(program)
        self.pending_seed = None
        try:
            self.database.initial_program_id = program.id
            self.database.initial_program_score = get_score(program.metrics or {})
        except Exception as e:
            logger.warning(f"Failed to set initial program score: {e}")

    # ------------------------------------------------------------------
    # Monitor and feedback setup
    # ------------------------------------------------------------------

    def _start_monitor(self, max_iterations: int):
        if not self.config.monitor.enabled:
            return None
        try:
            from skydiscover.extras.monitor import MonitorServer, create_monitor_callback

            server = MonitorServer(
                host=self.config.monitor.host,
                port=self.config.monitor.port,
                max_solution_length=self.config.monitor.max_solution_length,
            )
            server.set_config_summary(f"{self.name} | max_iter={max_iterations}")
            server.start()

            callback = create_monitor_callback(server, self.database, time.time())
            self.discovery_controller.monitor_callback = callback

            url = f"http://localhost:{server.port}/"
            print(f"\n  Live monitor: {url}\n", flush=True)
            logger.info(f"Live monitor: {url}")
            return server
        except Exception as e:
            logger.warning(f"Failed to start monitor: {e}")
            return None

    def _setup_human_feedback(self, monitor_server) -> None:
        if not (self.config.human_feedback_enabled or monitor_server):
            return
        try:
            from skydiscover.context_builder import HumanFeedbackReader

            path = self.config.human_feedback_file or os.path.join(
                self.output_dir, "human_feedback.md"
            )
            mode = getattr(self.config, "human_feedback_mode", "append")
            reader = HumanFeedbackReader(path, mode=mode)
            self.discovery_controller.feedback_reader = reader
            if monitor_server:
                monitor_server.set_feedback_reader(reader)
            logger.info(f"Human feedback: {path}")
        except Exception as e:
            logger.warning(f"Failed to set up human feedback: {e}")

    def _setup_monitor_summary(self, monitor_server) -> None:
        if not (monitor_server and self.config.monitor.summary_model):
            return
        try:
            monitor_server.configure_summary(
                model=self.config.monitor.summary_model,
                api_key=self.config.monitor.summary_api_key or "",
                api_base=self.config.monitor.summary_api_base,
                top_k=self.config.monitor.summary_top_k,
                interval=self.config.monitor.summary_interval,
            )
        except Exception as e:
            logger.warning(f"Failed to configure AI summary: {e}")

    def _push_existing_to_monitor(self) -> None:
        if not (self.discovery_controller.monitor_callback and self.database.programs):
            return
        for prog in self.database.programs.values():
            try:
                self.discovery_controller.monitor_callback(
                    prog, getattr(prog, "iteration_found", 0)
                )
            except Exception:
                logger.debug("Monitor callback failed for program %s", prog.id, exc_info=True)
        logger.info(f"Pushed {len(self.database.programs)} existing program(s) to monitor")

    def _install_signal_handlers(self) -> None:
        def on_signal(signum, frame):
            logger.info(f"Signal {signum} received, shutting down...")
            if self.discovery_controller is not None:
                self.discovery_controller.request_shutdown()

            def force_exit(signum, frame):
                sys.exit(128 + signum)

            # After the first termination signal, ensure subsequent SIGINT/SIGTERM
            # cause an immediate exit instead of re-running the soft handler.
            signal.signal(signal.SIGINT, force_exit)
            signal.signal(signal.SIGTERM, force_exit)

        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)

    # ------------------------------------------------------------------
    # Checkpointing and saving
    # ------------------------------------------------------------------

    def _sync_database(self) -> None:
        """Ensure we have the controller's latest database"""
        db = getattr(self.discovery_controller, "database", None)
        if db is not None and db is not self.database:
            self.database = db

    def _setup_logging(self) -> None:
        log_dir = self.config.log_dir or os.path.join(self.output_dir, "logs")
        setup_search_logging(log_level=self.config.log_level, log_dir=log_dir, name=self.name)

    def _load_initial_program(self) -> str:
        with open(self.initial_program_path, "r") as f:
            return f.read()

    def _save_checkpoint(self, iteration: int) -> None:
        if self._durable:
            self.save_checkpoint()
            return
        checkpoint_dir = os.path.join(self.output_dir, "checkpoints")
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{iteration}")
        os.makedirs(checkpoint_path, exist_ok=True)

        self.database.save(checkpoint_path, iteration)

        best = self._get_best_program()
        if best:
            with open(
                os.path.join(checkpoint_path, f"best_program{self.file_extension}"), "w"
            ) as f:
                f.write(best.solution)
            with open(os.path.join(checkpoint_path, "best_program_info.json"), "w") as f:
                from skydiscover.search.utils.checkpoint_manager import SafeJSONEncoder

                json.dump(
                    {
                        "id": best.id,
                        "generation": best.generation,
                        "iteration": best.iteration_found,
                        "current_iteration": iteration,
                        "metrics": best.metrics,
                        "language": best.language,
                        "timestamp": best.timestamp,
                        "saved_at": time.time(),
                    },
                    f,
                    indent=2,
                    cls=SafeJSONEncoder,
                )
            logger.info(f"Checkpoint {iteration}: best={format_metrics(best.metrics)}")

        logger.info(f"Checkpoint saved to {checkpoint_path}")

    def _load_checkpoint(self, checkpoint_path: str) -> None:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        self.database.load(checkpoint_path)
        logger.info(f"Loaded checkpoint (iteration {self.database.last_iteration})")

    def _get_best_program(self) -> Optional[Program]:
        if self.database.best_program_id:
            prog = self.database.get(self.database.best_program_id)
            if prog:
                return prog
        return self.database.get_best_program()

    def _save_best_program(self, program: Program) -> None:
        best_dir = os.path.join(self.output_dir, "best")
        os.makedirs(best_dir, exist_ok=True)

        code_path = os.path.join(best_dir, f"best_program{self.file_extension}")
        with open(code_path, "w") as f:
            f.write(program.solution)

        info_path = os.path.join(best_dir, "best_program_info.json")
        with open(info_path, "w") as f:
            from skydiscover.search.utils.checkpoint_manager import SafeJSONEncoder

            json.dump(
                {
                    "id": program.id,
                    "generation": program.generation,
                    "iteration": program.iteration_found,
                    "timestamp": program.timestamp,
                    "parent_id": program.parent_id,
                    "metrics": program.metrics,
                    "language": program.language,
                    "saved_at": time.time(),
                },
                f,
                indent=2,
                cls=SafeJSONEncoder,
            )

        if self.config.language == "image" and program.metadata:
            img = program.metadata.get("image_path")
            if img and os.path.exists(img):
                import shutil

                shutil.copy2(img, os.path.join(best_dir, "best_image" + os.path.splitext(img)[1]))

        logger.info(f"Best program saved to {best_dir}")
