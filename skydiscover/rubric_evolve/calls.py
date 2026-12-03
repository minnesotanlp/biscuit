"""Durable model calls for rubric evolution: one stored request per job, plain-text user message, JSON reply."""
import asyncio
import copy
import hashlib

from skydiscover.rubric_evolve.qrubric import parse_object
from skydiscover.rubric_evolve.store import JsonCalls

# Output cap (reasoning included) for R0, audit, proposer and judge calls, the same as the scorer's.
MAX_TOKENS = 65536


def _text(payload):
    if not isinstance(payload, str):
        raise TypeError("Rubric-evolution messages are plain text")
    return payload


def text_calls(pool, store, *, max_tokens=MAX_TOKENS, reasoning_effort="high"):
    return JsonCalls(pool, store, max_tokens=max_tokens, reasoning_effort=reasoning_effort, encode=_text, decode=parse_object)


# A rate-limited request (HTTP 429) is rejected before any output, so it waits (base seconds plus a spread
# taken from the job name, so concurrent tasks do not retry together) and is sent again without using up an attempt,
# at most len(RATE_LIMIT_WAITS) times per call; after that a 429 counts as an attempt.
RATE_LIMIT_WAITS = (30, 60, 120, 240, 480)


def _rate_limited(r):
    try:
        return r["status"] == "api_error" and int(r.get("status_code") or 0) == 429
    except (TypeError, ValueError):
        return False


async def ask_checked(calls, key, system, user, check, attempts=3, sleep=asyncio.sleep):
    """Up to `attempts` stored requests (key, key#retry1, ...), plus waits on HTTP 429; returns (checked value or None,
    requests made)."""
    tried, used, waited, n = [], 0, 0, 0
    while used < attempts:
        job = key if n == 0 else f"{key}#retry{n}"
        n += 1
        r = await calls.ask(job, system, user)
        row = {"job": job, "status": r["status"]}
        if _rate_limited(r) and waited < len(RATE_LIMIT_WAITS):
            base = RATE_LIMIT_WAITS[waited]
            waited += 1
            tried.append(row | {"rate_limited": True})
            await sleep(base + int(hashlib.sha256(job.encode()).hexdigest(), 16) % base)
            continue
        used += 1
        if r["status"] == "ok":
            value = check(r["data"])
            if value is not None:
                tried.append(row)
                return value, tried
            row["status"] = "invalid"
        tried.append(row)
    return None, tried


def evolve_model(resources, max_tokens=MAX_TOKENS):
    """The generator's model settings with the judge and proposer sampling."""
    model = copy.deepcopy(resources.config.llm.models[0])
    model.temperature = 0.7
    model.reasoning_effort = "high"
    model.max_tokens = max_tokens
    return model
