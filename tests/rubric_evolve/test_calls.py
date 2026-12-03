import asyncio
from types import SimpleNamespace

from skydiscover.llm.base import LLMResponse
from skydiscover.rubric_evolve import calls as K
from skydiscover.rubric_evolve.store import StudyStore


class FakePool:
    def __init__(self, texts):
        self.texts, self.sent = list(texts), []
        self.models_cfg = [SimpleNamespace(name="fake", api_base="", temperature=0.7)]

    async def generate(self, system, messages, **kwargs):
        self.sent.append(messages[-1]["content"])
        return LLMResponse(text=self.texts.pop(0), finish_reason="stop")


def test_text_calls_store_plain_text_and_retry_invalid(tmp_path):
    store = StudyStore(tmp_path / "s", {"t": 1}, None)
    pool = FakePool(['not json', '```json\n{"ok": 1}\n```'])
    c = K.text_calls(pool, store)
    value, tried = asyncio.run(K.ask_checked(c, "evolve_anchor/x", "SYS", "plain user text", lambda d: d if d.get("ok") else None))
    assert value == {"ok": 1} and [t["status"] for t in tried] == ["format_error", "ok"]
    assert pool.sent == ["plain user text", "plain user text"]
    value2, _ = asyncio.run(K.ask_checked(K.text_calls(FakePool([]), store), "evolve_anchor/x", "SYS", "plain user text",
                                          lambda d: d if d.get("ok") else None))
    assert value2 == {"ok": 1}
    assert {e["started"]["role"] for e in store.runtime["calls"].values()} == {"evolve_anchor"}


def test_check_rejection_is_retried_and_exhaustion_returns_none(tmp_path):
    store = StudyStore(tmp_path / "s", {"t": 2}, None)
    pool = FakePool(['{"ok": 0}', '{"ok": 0}', '{"ok": 0}'])
    value, tried = asyncio.run(K.ask_checked(K.text_calls(pool, store), "evolve_joint/y", "SYS", "u",
                                             lambda d: d if d.get("ok") else None))
    assert value is None and [t["status"] for t in tried] == ["invalid"] * 3
    assert [t["job"] for t in tried] == ["evolve_joint/y", "evolve_joint/y#retry1", "evolve_joint/y#retry2"]


def test_rubric_side_output_cap_is_65536_and_can_be_pinned():
    import copy as _copy
    res = SimpleNamespace(config=SimpleNamespace(llm=SimpleNamespace(models=[SimpleNamespace(name="m", max_tokens=4096)])))
    assert K.MAX_TOKENS == 65536
    assert K.evolve_model(res).max_tokens == 65536 and K.text_calls(FakePool([]), None).max_tokens == 65536
    assert K.evolve_model(_copy.deepcopy(res), max_tokens=32768).max_tokens == 32768
    assert res.config.llm.models[0].max_tokens == 4096


def test_json_calls_without_hooks_keep_json_payloads(tmp_path):
    store = StudyStore(tmp_path / "s", {"t": 3}, None)
    pool = FakePool(['{"a": 1}'])
    from skydiscover.rubric_evolve.store import JsonCalls
    r = asyncio.run(JsonCalls(pool, store).ask("role/k", "SYS", {"x": 1}))
    assert r["status"] == "ok" and r["data"] == {"a": 1} and pool.sent == ['{"x":1}']


class RateLimited:
    """Answers HTTP 429 for the first `n` jobs, then a valid reply."""

    def __init__(self, n, code=429):
        self.n, self.code, self.jobs = n, code, []

    async def ask(self, job, system, user):
        self.jobs.append(job)
        if len(self.jobs) <= self.n:
            return {"status": "api_error", "status_code": self.code, "data": None, "job": job}
        return {"status": "ok", "data": {"ok": 1}, "job": job}


def test_rate_limited_requests_wait_and_do_not_use_up_attempts():
    """Some providers answer HTTP 429 in bursts, where three immediate attempts would all fail."""
    waits = []

    async def sleep(s):
        waits.append(s)
    calls = RateLimited(4)
    value, tried = asyncio.run(K.ask_checked(calls, "evolve_anchor/s12", "SYS", "u", lambda d: d, attempts=3, sleep=sleep))
    assert value == {"ok": 1}
    assert calls.jobs == ["evolve_anchor/s12"] + [f"evolve_anchor/s12#retry{i}" for i in range(1, 5)]
    assert [t.get("rate_limited", False) for t in tried] == [True, True, True, True, False]
    assert len(waits) == 4 and all(b <= w < 2 * b for w, b in zip(waits, K.RATE_LIMIT_WAITS))


def test_rate_limit_waits_are_bounded_then_429_counts_as_an_attempt():
    async def sleep(s):
        pass
    calls = RateLimited(100)
    value, tried = asyncio.run(K.ask_checked(calls, "evolve_joint/x", "SYS", "u", lambda d: d, attempts=3, sleep=sleep))
    assert value is None and len(tried) == len(K.RATE_LIMIT_WAITS) + 3


def test_other_api_errors_are_not_waited_on():
    async def sleep(s):
        raise AssertionError("no wait")
    value, tried = asyncio.run(K.ask_checked(RateLimited(1, code=500), "evolve_joint/y", "SYS", "u", lambda d: d,
                                             attempts=3, sleep=sleep))
    assert value == {"ok": 1} and [t["status"] for t in tried] == ["api_error", "ok"]
