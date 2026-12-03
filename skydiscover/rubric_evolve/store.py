"""Durable model calls for a run: each job's request and reply are stored once, with a call ledger, a call budget and a
pause on an exhausted provider balance, so an interrupted run resumes from the stored calls."""

from __future__ import annotations

import asyncio
import copy
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from skydiscover.evaluation import EvaluationResult
from skydiscover.evaluation.rubric import _hash, _json, _routing, _strict_object
from skydiscover.search.utils.checkpoint_manager import StateJournal, _write_state_payload, read_state_file

VERSION = "biscuit-search-1"


@dataclass(frozen=True)
class Candidate:
    id: str
    solution: str
    evidence: Any
    parent_id: Optional[str] = None
    solution_score: Optional[float] = None
    feedback: str = ""
    status: str = "ok"
    generation_record: dict = field(default_factory=dict)
    rubric_id: Optional[str] = None
    metrics: dict = field(default_factory=dict)
    criterion_records: dict = field(default_factory=dict)

    def blind_view(self):
        return {"solution": self.solution, "execution_evidence": copy.deepcopy(self.evidence)}

    @property
    def content_id(self):
        return _hash(self.solution)


class BudgetExhausted(BaseException):
    """Stop orchestration immediately; never turn quota exhaustion into a bad solution."""


class ProviderQuotaExhausted(BudgetExhausted):
    """Pause on a confirmed billing rejection without treating it as quality evidence."""


class ProviderQuotaGate:
    """One circuit breaker shared by the task stores in a matrix worker."""

    def __init__(self):
        self.rejection = None

    def check(self):
        if self.rejection is not None:
            raise ProviderQuotaExhausted("Provider returned HTTP 402; replenish before resuming")


class StudyStore:
    """Checksummed jobs and an explicit call ledger, reusing checkpoint primitives."""

    def __init__(self, directory, identity, max_api_calls, secret_values=(), *,
                 quota_gate=None, resume_provider_quota=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.identity = _hash(identity)
        self.max_api_calls = max_api_calls
        self.secrets = tuple(s for s in secret_values if s)
        self.runtime_path = self.directory / "runtime.json"
        self.runtime = (
            read_state_file(self.runtime_path)
            if self.runtime_path.exists()
            else {
                "version": VERSION,
                "identity": self.identity,
                "max_api_calls": max_api_calls,
                "calls": {},
                "scores": {},
                "score_progress": {},
                "diagnostics": {},
            }
        )
        if (
            self.runtime.get("version") != VERSION
            or self.runtime["identity"] != self.identity
            or self.runtime["max_api_calls"] != max_api_calls
        ):
            raise ValueError("Study configuration changed; use a new output directory")
        self.journal = StateJournal(
            self.runtime_path, self.identity, self.runtime.get("journal_sequence", 0), self.write
        )
        self.journal.replay(self.runtime)
        self.cache = {k: EvaluationResult(**v) for k, v in self.runtime["scores"].items()}
        self.progress = self.runtime["score_progress"]
        self.diagnostics = {
            k: EvaluationResult(**v) for k, v in self.runtime["diagnostics"].items()
        }
        self.quota_gate = quota_gate if quota_gate is not None else ProviderQuotaGate()
        if self.runtime.get("provider_pause"):
            if resume_provider_quota:
                self.runtime.setdefault("provider_resumptions", []).append(
                    self.runtime.pop("provider_pause")
                )
            else:
                self.quota_gate.rejection = self.runtime["provider_pause"]
        self.request_locks = {}
        self.measurement_locks = {}
        self.save()

    def write(self, path, value):
        encoded = _json(value)
        if any(s in encoded for s in self.secrets):
            raise ValueError("Refusing to persist credential content")
        _write_state_payload(path, encoded)

    def save(self):
        self.runtime["scores"] = {k: asdict(v) for k, v in self.cache.items()}
        self.runtime["score_progress"] = self.progress
        self.runtime["diagnostics"] = {k: asdict(v) for k, v in self.diagnostics.items()}
        self.runtime["journal_sequence"] = self.journal.sequence
        self.write(self.runtime_path, self.runtime)
        self.journal.compact()

    def save_score(self, result):
        key = result.transient_artifacts.get("rubric_scoring", {}).get("cache_key")
        if key is None:
            return
        updates, deletes = [], []
        for name, values in (("scores", self.cache), ("score_progress", self.progress)):
            if key in values:
                value = asdict(values[key]) if name == "scores" else values[key]
                updates.append(([name, key], value))
            else:
                deletes.append([name, key])
        self.journal.append(updates, deletes)

    def check_call_budget(self):
        # Check and persist reservation before the next await. The event guard
        # also rejects oversubscription without charging an unsent request.
        self.quota_gate.check()
        if self.max_api_calls is not None and self.calls_used >= self.max_api_calls:
            raise BudgetExhausted("Study API request budget exhausted")

    def record_call(self, event):
        event = copy.deepcopy(event)
        cid = event["call_id"]
        if (
            event["event"] == "started"
            and cid not in self.runtime["calls"]
            and self.max_api_calls is not None
            and len(self.runtime["calls"]) >= self.max_api_calls
        ):
            raise BudgetExhausted("Study API request budget exhausted")
        self.runtime["calls"].setdefault(cid, {})[event["event"]] = event
        rejected = event["event"] == "finished" and event.get("status_code") == 402
        if rejected:
            self.runtime["provider_pause"] = {
                "call_id": cid, "role": event.get("role"), "status_code": 402,
            }
            self.quota_gate.rejection = self.runtime["provider_pause"]
        updates = [(["calls", cid], self.runtime["calls"][cid])]
        if rejected:
            updates.append((["provider_pause"], self.runtime["provider_pause"]))
        key = event.get("cache_key")
        if event.get("role") == "rubric_measurement" and key in self.progress:
            updates.append((["score_progress", key], self.progress[key]))
        self.journal.append(updates)
        # Let a rejected generation commit its failed attempt before stopping.
        # Other roles must stop before saving derived labels or selection results.
        if rejected and event.get("role") != "solution_generation":
            self.quota_gate.check()

    def path(self, key):
        return self.directory / "jobs" / (_hash(key) + ".json")

    def read(self, key):
        return read_state_file(self.path(key)) if self.path(key).exists() else None

    def put(self, key, value):
        self.write(self.path(key), value)

    def freeze(self, key, value):
        value = json.loads(_json(value))
        old = self.read(key)
        if old is not None and old != value:
            raise ValueError(f"Frozen artifact changed: {key}")
        self.put(key, value)
        return value

    def record_step(self, event):
        self.save()

    @property
    def calls_used(self):
        return len(self.runtime["calls"])


def model_identity(models):
    return [
        {
            **{
                name: getattr(model, name, None)
                for name in (
                    "name",
                    "weight",
                    "temperature",
                    "top_p",
                    "max_tokens",
                    "reasoning_effort",
                    "timeout",
                    "retries",
                    "single_request",
                )
            },
            "endpoint_sha256": _hash(model.api_base or ""),
            **_routing(model),
        }
        for model in models
    ]


def _reject_json_constant(value):
    raise ValueError("Nonfinite JSON constant")


class JsonCalls:
    """Exactly one stored model request per logical job; malformed output stays recorded."""

    def __init__(self, pool, store, *, max_tokens=8192, reasoning_effort="high", encode=None, decode=None):
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("Invalid JSON role token budget")
        self.pool = pool
        self.store = store
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        # Optional message encoder and reply decoder (rubric evolution sends plain text, reads JSON in prose).
        self.encode = encode
        self.decode = decode

    async def ask(self, key, system, payload):
        lock = self.store.request_locks.setdefault(key, asyncio.Lock())
        async with lock:
            return await self._ask(key, system, payload)

    async def _ask(self, key, system, payload):
        options = {
            "max_tokens": self.max_tokens,
            "reasoning_effort": self.reasoning_effort,
            "retries": 0,
            "single_request": True,
        }
        content = self.encode(payload) if self.encode is not None else _json(payload)
        if self.encode is None and system.startswith("BISCUIT RUBRIC MUTATION"):
            # Stable cache identity without alphabetical placement of the task
            # after all the long evidence. Other roles keep their serialization.
            ordered = json.loads(content)
            priority = (
                "task",
                "rubric_parent",
                "focus",
                "diagnostic_overview",
                "local_memory",
                "global_memory",
                "diagnostic_material",
            )
            first = {key: ordered.pop(key) for key in priority if key in ordered}
            content = json.dumps(
                {**first, **ordered}, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
        messages = [{"role": "user", "content": content}]
        fingerprint = _hash([system, messages, options, model_identity(self.pool.models_cfg)])
        saved = self.store.read(key)
        if saved:
            if saved["fingerprint"] != fingerprint:
                raise ValueError(f"Cached request changed: {key}")
            if saved["status"] == "started":
                return {"status": "unconfirmed", "data": None, "job": key}
        previous_requests = []
        if saved and saved.get("status_code") == 402:
            # Only confirmed rejections can be replayed. Unknown requests remain
            # charged and are never silently sent a second time.
            self.store.check_call_budget()
            previous_requests = saved.get("previous_requests", []) + [
                {k: v for k, v in saved.items() if k != "previous_requests"}
            ]
            saved = None
        if saved is None:
            self.store.check_call_budget()
            cid = str(uuid.uuid4())
            saved = {
                "status": "started",
                "fingerprint": fingerprint,
                "call_id": cid,
                "system": system,
                "messages": messages,
                "options": options,
            }
            if previous_requests:
                saved["previous_requests"] = previous_requests
            self.store.put(key, saved)
            event = {
                "call_id": cid,
                "role": key.split("/")[0],
                "job": key,
                "request_sha256": _hash(messages),
                "models": model_identity(self.pool.models_cfg),
            }
            self.store.record_call({**event, "event": "started"})
            start = time.monotonic()
            try:
                response = await self.pool.generate(system, messages, **options)
                saved.update(
                    status="returned",
                    text=response.text,
                    finish_reason=response.finish_reason,
                    usage=response.usage.to_dict() if response.usage else None,
                    response_id=response.response_id,
                    model=response.model,
                    system_fingerprint=response.system_fingerprint,
                )
            except Exception as exc:
                saved.update(
                    status="api_error",
                    error_type=type(exc).__name__,
                    status_code=getattr(exc, "status_code", None),
                    usage=None,
                )
            saved["wall_seconds"] = time.monotonic() - start
            self.store.put(key, saved)
            self.store.record_call(
                {
                    **event,
                    "event": "finished",
                    **{
                        k: v
                        for k, v in saved.items()
                        if k not in {"system", "messages", "options", "fingerprint"}
                    },
                }
            )
        if (
            saved.get("call_id") in self.store.runtime["calls"]
            and "finished" not in self.store.runtime["calls"][saved["call_id"]]
            and saved["status"] in {"returned", "api_error"}
        ):
            event = self.store.runtime["calls"][saved["call_id"]]["started"]
            self.store.record_call(
                {
                    **event,
                    "event": "finished",
                    **{
                        k: v
                        for k, v in saved.items()
                        if k not in {"system", "messages", "options", "fingerprint"}
                    },
                }
            )
        if saved["status"] != "returned":
            return {
                "status": saved["status"],
                "data": None,
                "job": key,
                "status_code": saved.get("status_code"),
                "error_type": saved.get("error_type"),
            }
        if saved.get("finish_reason") != "stop":
            return {"status": "format_error", "reason": "truncated", "data": None, "job": key}
        try:
            if self.decode is not None:
                data = self.decode(saved["text"])
            else:
                data = json.loads(
                    saved["text"],
                    parse_constant=_reject_json_constant,
                    object_pairs_hook=_strict_object,
                )
            if not isinstance(data, dict):
                raise ValueError("Expected JSON object")
        except (ValueError, TypeError):
            return {"status": "format_error", "data": None, "job": key}
        return {"status": "ok", "data": data, "job": key}
