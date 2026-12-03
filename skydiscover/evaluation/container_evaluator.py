"""Containerized evaluator: runs evaluate.sh inside a persistent Docker container."""

import asyncio
import json
import logging
import math
import os
import subprocess
import time
import uuid
from typing import Dict, List, Optional, Tuple

from skydiscover.config import EvaluatorConfig
from skydiscover.evaluation.evaluation_result import EvaluationResult
from skydiscover.utils.async_utils import TaskPool
from skydiscover.utils.metrics import format_metrics

logger = logging.getLogger(__name__)


class ContainerizedEvaluator:
    """Evaluates programs by running them inside a persistent Docker container.

    The benchmark directory must contain:
      - Dockerfile
      - evaluate.sh  (called as: evaluate.sh <solution_path> <mode>)

    Any data files or other resources needed by evaluate.sh, such as a
    requirements.txt or data files, are the benchmark's own concern — the
    framework imposes no structure on them.

    evaluate.sh receives two arguments:
      1. ``<solution_path>`` — absolute path to the candidate program inside
         the container (e.g. ``/tmp/candidate_abc123.py``).
      2. ``<mode>`` — either ``"train"`` or ``"test"``.

         - **train**: called during the optimization loop in the process
           of iterating towards a single solution. This may be called multiple
           times per program, thus should be relatively fast.
         - **test**: called at publish time (e.g. end-of-run best program).
           Should be the authoritative, full evaluation, which will be used
           for reporting and leaderboard ranking.

         Evaluators that don't need the distinction can ignore the mode.

    evaluate.sh writes a single JSON object to stdout::

        {
          "status": "success" | "error" | "timeout",
          "combined_score": <float>,
          "metrics": {<str>: <float>},
          "artifacts": {<str>: <str>}   // optional
        }

    Exit codes:
      0 — evaluation completed (score may still reflect failure)
      1 — evaluator itself crashed (infrastructure problem)

    The image is built once at init time (Docker's layer cache makes
    subsequent builds near-instant when nothing changed).

    A single container is started at init time and reused across evaluations.
    Each evaluation injects its candidate file via stdin (no host filesystem
    dependency) and runs evaluate.sh with docker exec.  Concurrent evaluations
    are safe because each uses a unique path inside the container's /tmp.

    Design note: ``_run_single_in_container`` is intentionally a plain method
    (not async) so it can be overridden by adapters targeting other container
    interfaces (e.g. Harbor's /solution + /logs/verifier/reward.json).
    """

    def __init__(
        self,
        benchmark_dir: str,
        config: EvaluatorConfig,
        max_concurrent: int = 4,
        env_vars: Optional[Dict[str, str]] = None,
    ):
        self.benchmark_dir = os.path.abspath(benchmark_dir)
        self.config = config
        self.program_suffix = config.file_suffix
        self.task_pool = TaskPool(max_concurrency=max_concurrent)
        self.llm_judge = None
        self.env_vars = dict(env_vars or {})
        if self.env_vars:
            logger.info(
                f"Passing {len(self.env_vars)} environment variables to container: {list(self.env_vars.keys())}"
            )
        self.image_tag = self._build_image()
        self.container_id = self._start_container()
        logger.info(f"ContainerizedEvaluator ready: container={self.container_id[:12]}")

    def close(self):
        """Stop and remove the persistent container."""
        cid = getattr(self, "container_id", None)
        if cid:
            try:
                logger.info(f"Stopping container {cid[:12]}...")
                subprocess.run(
                    ["docker", "stop", cid],
                    capture_output=True,
                    timeout=30,
                    check=True,
                )
            except subprocess.TimeoutExpired:
                logger.warning(f"Timed out stopping container {cid[:12]}, killing...")
                try:
                    subprocess.run(["docker", "kill", cid], capture_output=True, timeout=10)
                except Exception:
                    logger.warning(f"Failed to kill container {cid[:12]}", exc_info=True)
            except Exception:
                logger.warning(f"Failed to stop container {cid[:12]}", exc_info=True)
            finally:
                self.container_id = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        """Safety net: stop the container if close() was never called."""
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Public API — mirrors Evaluator's interface
    # ------------------------------------------------------------------

    async def evaluate_program(
        self,
        program_solution: str,
        program_id: str = "",
        mode: str = "train",
    ) -> EvaluationResult:
        """Evaluate one candidate program and return scores.

        Args:
            program_solution: Source code (or path, for image mode) of the candidate.
            program_id: Optional identifier for logging.
            mode: ``"train"`` for hot-loop evaluation, ``"test"`` for
                  authoritative/publish evaluation.
        """
        # Optional study-wide CPU/container capacity. Ordinary native runs keep
        # their existing behavior; waiting for a slot is not execution time.
        limit = getattr(self, "execution_semaphore", None)
        if limit is not None:
            async with limit:
                return await self._evaluate_program(program_solution, program_id, mode)
        return await self._evaluate_program(program_solution, program_id, mode)

    async def _evaluate_program(self, program_solution, program_id, mode):
        start_time = time.time()
        label = f" {program_id}" if program_id else ""

        last_exception = None
        for attempt in range(self.config.max_retries + 1):
            try:
                work = asyncio.get_running_loop().run_in_executor(
                    None, self._run_container, program_solution, mode
                )
                if (
                    getattr(self._run_container, "__func__", None)
                    is ContainerizedEvaluator._run_container
                ):
                    # The built-in worker bounds injection, execution and cleanup
                    # at the subprocess. An event-loop timer also charges time
                    # waiting for an executor thread or a busy loop, and can
                    # discard a result the subprocess already returned on time.
                    result = await work
                else:
                    # Custom adapters may not bound all their blocking calls.
                    # Preserve their existing watchdog until they opt into the
                    # standard, subprocess-bounded worker implementation.
                    result = await asyncio.wait_for(work, timeout=self.config.timeout)
                elapsed = time.time() - start_time
                logger.info(
                    f"Evaluated program{label} [{mode}] in {elapsed:.2f}s:"
                    f" {format_metrics(result.metrics)}"
                )
                return result

            except asyncio.TimeoutError:
                logger.error(f"Container timed out after {self.config.timeout}s{label}")
                return EvaluationResult(
                    metrics={"error": 0.0, "timeout": True}, status="scoring_error"
                )

            except Exception as e:
                last_exception = e
                logger.warning(
                    f"Attempt {attempt + 1}/{self.config.max_retries + 1} failed{label}: {e}"
                )
                if attempt < self.config.max_retries:
                    await asyncio.sleep(1.0)

        logger.error(f"All attempts failed{label}: {last_exception}")
        return EvaluationResult(metrics={"error": 0.0}, status="scoring_error")

    async def evaluate_batch(
        self,
        programs: List[Tuple[str, str]],
    ) -> List[EvaluationResult]:
        """Evaluate multiple programs concurrently.

        Args:
            programs: List of (solution, program_id) tuples.

        Returns:
            Results in the same order as *programs*.
        """
        return await self.task_pool.gather(
            coros=[self.evaluate_program] * len(programs),
            args_list=list(programs),
        )

    # ------------------------------------------------------------------
    # Container interaction — override for alternative interfaces
    # ------------------------------------------------------------------

    def _run_container(self, program_solution: str, mode: str) -> EvaluationResult:
        """Inject the candidate program and run evaluate.sh inside the container.

        Uses a unique /tmp path per call so concurrent evaluations don't collide.

        Override this method to target a different container interface
        (e.g. Harbor: cp to /solution/, read reward from /logs/verifier/reward.json).
        """
        try:
            candidate_path = self._inject_file(program_solution, self.program_suffix)
        except subprocess.TimeoutExpired:
            return EvaluationResult(
                metrics={"error": 0.0, "timeout": True},
                artifacts={"error": "Candidate file injection timed out", "timeout_stage": "injection"},
                status="scoring_error",
            )
        try:
            return self._run_single_in_container(candidate_path, mode)
        finally:
            self._cleanup_file(candidate_path)

    def _run_single_in_container(self, candidate_path: str, mode: str) -> EvaluationResult:
        """Execute evaluate.sh inside the container and parse its JSON output."""
        try:
            # Build docker exec command with environment variables
            cmd = ["docker", "exec"]
            for key, value in self.env_vars.items():
                cmd.extend(["-e", f"{key}={value}"])
            cmd.extend(
                [
                    self.container_id,
                    "/benchmark/evaluate.sh",
                    candidate_path,
                    mode,
                ]
            )

            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config.timeout,
            )
        except subprocess.TimeoutExpired:
            logger.error(f"docker exec timed out after {self.config.timeout}s")
            return EvaluationResult(
                metrics={"error": 0.0, "timeout": True},
                artifacts={
                    "error": f"docker exec timed out after {self.config.timeout}s",
                    "timeout_stage": "execution",
                },
                status="scoring_error",
            )
        if proc.returncode != 0:
            logger.error(f"Evaluator exited with code {proc.returncode}:\n{proc.stderr}")
            return EvaluationResult(
                metrics={"error": 0.0},
                artifacts={"stderr": proc.stderr, "exit_code": str(proc.returncode)},
                status="scoring_error",
            )

        result = self._parse_output(proc.stdout)
        # Always surface stderr (e.g. warnings, partial tracebacks) even on
        # successful exit — the evaluator may have caught the error internally
        # and returned valid JSON, but stderr still has useful context.
        if proc.stderr.strip():
            result.artifacts.setdefault("stderr", proc.stderr)
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _inject_file(self, content: str, suffix: str) -> str:
        """Write content to a unique temp file inside the container via stdin."""
        path = f"/tmp/{uuid.uuid4().hex}{suffix}"
        try:
            inject = subprocess.run(
                ["docker", "exec", "-i", self.container_id, "tee", path],
                input=content.encode(),
                capture_output=True,
                timeout=min(self.config.timeout, 30),
            )
            if inject.returncode != 0:
                raise RuntimeError(f"Failed to inject file into container: {inject.stderr.decode()}")
        except (subprocess.SubprocessError, OSError, RuntimeError):
            self._cleanup_file(path)
            raise
        return path

    def _remove_file(self, path: str) -> None:
        """Remove a file inside the container."""
        subprocess.run(
            ["docker", "exec", self.container_id, "rm", "-f", path],
            capture_output=True,
            timeout=min(self.config.timeout, 30),
            check=True,
        )

    def _cleanup_file(self, path: str) -> None:
        """Bound housekeeping without replacing an already completed evaluation."""
        try:
            self._remove_file(path)
        except (subprocess.SubprocessError, OSError) as exc:
            logger.warning("Candidate cleanup failed (%s)", type(exc).__name__)

    def _parse_output(self, stdout: str) -> EvaluationResult:
        try:
            data = json.loads(stdout.strip())
            if not isinstance(data, dict):
                raise ValueError("Expected an evaluator JSON object")
            raw_metrics = data.get("metrics", {})
            raw_artifacts = data.get("artifacts", {})
            if not isinstance(raw_metrics, dict) or not isinstance(raw_artifacts, dict):
                raise ValueError("Invalid evaluator metrics/artifacts")
            metrics = {k: float(v) for k, v in raw_metrics.items() if isinstance(v, (int, float))}
            supplied_score = raw_metrics.get("combined_score", data.get("combined_score"))
            if "combined_score" in raw_metrics or "combined_score" in data:
                if type(supplied_score) not in (int, float) or not math.isfinite(supplied_score):
                    raise ValueError("Invalid official combined_score")
                metrics["combined_score"] = float(supplied_score)
            # Missing scores stay missing; score-free diagnostic results are allowed.
            artifacts = {k: str(v) for k, v in raw_artifacts.items()}
            declared = data.get("status", "error")
            if declared == "success":
                status = "ok"
            elif (
                declared == "invalid_candidate"
                or raw_artifacts.get("diagnostic_status") == "invalid_candidate"
            ):
                status = "invalid_candidate"
            else:
                status = "scoring_error"
            if declared != "success":
                artifacts.setdefault("status", str(declared))
            return EvaluationResult(metrics=metrics, artifacts=artifacts, status=status)
        except (ValueError, TypeError, OverflowError) as exc:
            logger.error("Invalid evaluator response: %s", type(exc).__name__)
            return EvaluationResult(
                metrics={"error": 0.0}, artifacts={"raw_output": stdout}, status="scoring_error"
            )

    def _start_container(self) -> str:
        """Start a persistent container and return its ID."""
        # Build docker run command with environment variables
        cmd = ["docker", "run", "-d", "--rm"]
        for key, value in self.env_vars.items():
            cmd.extend(["-e", f"{key}={value}"])
        cmd.extend(["--entrypoint", "sleep", self.image_tag, "infinity"])

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()

    def _build_image(self) -> str:
        norm = os.path.normpath(self.benchmark_dir)
        name = os.path.basename(norm)
        # Include parent dir to avoid tag collisions when multiple benchmarks
        # share the same leaf directory name (e.g. "evaluator").
        parent = os.path.basename(os.path.dirname(norm))
        if parent and name == "evaluator":
            name = f"{parent}-{name}"
        tag = f"skydiscover-{name}:latest"

        logger.info(f"Building Docker image: {tag} (from {self.benchmark_dir})")
        result = subprocess.run(
            ["docker", "build", "-t", tag, self.benchmark_dir],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Docker build failed for {self.benchmark_dir}:\n{result.stderr}")
        return tag
