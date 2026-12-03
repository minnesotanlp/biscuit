"""The command-line entry prepares missing inputs, runs the search, writes readable outputs, and resumes without
sending any request again."""
import json
import uuid

from biscuit import __main__ as CLI
from biscuit import r0 as R0
from skydiscover.llm.base import LLMResponse
from skydiscover.llm.llm_pool import LLMPool
from tests.biscuit import fake_model, synthetic as Y

ARGS = ["--generations", "8", "--every", "2", "--tail", "2", "--concurrency", "1"]


def fake_with_preparation(trace):
    base = fake_model.make(trace)

    async def generate(self, system, messages, **kw):
        if system == R0.WRITE:
            trace.append({"role": "r0_write"})
            return LLMResponse(text=json.dumps({"questions": Y.QS}), finish_reason="stop")
        if system == R0.AUDIT:
            trace.append({"role": "r0_audit"})
            return LLMResponse(text=json.dumps({"add": [], "fix": [], "fix_questions": []}), finish_reason="stop")
        if system is None:
            trace.append({"role": "zero_shot"})
            return LLMResponse(text=Y.INITIAL_ANSWER, finish_reason="stop")
        return await base(self, system, messages, **kw)
    return generate


def write_task(tmp_path, **extra):
    path = tmp_path / "task.json"
    path.write_text(json.dumps({"id": Y.TID, "messages": Y.MESSAGES, "reference_rubrics": Y.REFS["examples"],
                                "background": Y.REFS["background"], **extra}))
    return path


def test_prepares_runs_and_resumes(tmp_path, monkeypatch):
    trace = []
    monkeypatch.setattr(LLMPool, "generate", fake_with_preparation(trace))
    monkeypatch.setattr(uuid, "uuid4", fake_model.counting_uuid4())
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-7f3a9c1e5b")
    out = tmp_path / "out"
    argv = ["--task", str(write_task(tmp_path)), "--out", str(out)] + ARGS
    assert CLI.main(argv) == 0
    roles = [c["role"] for c in trace]
    assert roles[:3] == ["r0_write", "r0_audit", "zero_shot"] and "proposer" in roles and "judge_anchor" in roles
    prepared = json.loads((out / "task.json").read_text())
    assert prepared["rubric"] == Y.QS and prepared["initial_answer"] == Y.INITIAL_ANSWER
    for name in ("final_rubric.json", "rubric_versions.json", "ranking.json", "top1.md", "result.json", "r0_log.json"):
        assert (out / name).exists(), name
    assert json.loads((out / "result.json").read_text())["status"] == "complete"
    top10 = json.loads((out / "top10.json").read_text())
    assert 1 <= len(top10) <= 10 and len({t["sha256"] for t in top10}) == len(top10)
    assert top10[0]["solution"] == (out / "top1.md").read_text()
    n = len(trace)
    assert CLI.main(argv) == 0
    assert len(trace) == n                                  # a finished run resumes with no request


def test_keys_never_stored(tmp_path, monkeypatch):
    trace = []
    monkeypatch.setattr(LLMPool, "generate", fake_with_preparation(trace))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-7f3a9c1e5b")
    out = tmp_path / "out"
    assert CLI.main(["--task", str(write_task(tmp_path, rubric=Y.QS, initial_answer=Y.INITIAL_ANSWER)), "--out", str(out)] + ARGS) == 0
    for f in out.rglob("*"):
        if f.is_file():
            assert b"sk-test-7f3a9c1e5b" not in f.read_bytes(), f


def test_missing_key_and_background_are_reported(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path = write_task(tmp_path)
    try:
        CLI.main(["--task", str(path), "--out", str(tmp_path / "a")])
        raise AssertionError("expected an exit")
    except SystemExit as e:
        assert "DEEPSEEK_API_KEY" in str(e)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-7f3a9c1e5b")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    path.write_text(json.dumps({"id": "t", "messages": Y.MESSAGES, "reference_rubrics": Y.REFS["examples"]}))
    try:
        CLI.main(["--task", str(path), "--out", str(tmp_path / "b")])
        raise AssertionError("expected an exit")
    except SystemExit as e:
        assert "TAVILY_API_KEY" in str(e)


def test_inputs_can_be_prepared_by_another_backbone(tmp_path, monkeypatch):
    """A run can search with GPT-OSS from inputs that DeepSeek prepared."""
    models = []
    inner = fake_with_preparation([])

    async def generate(self, system, messages, **kw):
        models.append((system, self.models_cfg[0].name, self.models_cfg[0].api_key))
        return await inner(self, system, messages, **kw)
    monkeypatch.setattr(LLMPool, "generate", generate)
    monkeypatch.setattr(uuid, "uuid4", fake_model.counting_uuid4())
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-7f3a9c1e5b")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-1d2e3f")
    out = tmp_path / "out"
    argv = ["--task", str(write_task(tmp_path)), "--out", str(out), "--backbone", "gpt-oss-120b",
            "--prepare-backbone", "deepseek"] + ARGS
    assert CLI.main(argv) == 0
    prepared = {s: (m, k) for s, m, k in models if s in (R0.WRITE, R0.AUDIT, None)}
    assert set(prepared) == {R0.WRITE, R0.AUDIT, None}
    assert set(prepared.values()) == {("deepseek-flash", "sk-test-7f3a9c1e5b")}
    searched = {(m, k) for s, m, k in models if s not in (R0.WRITE, R0.AUDIT, None)}
    assert searched == {("openai/gpt-oss-120b", "sk-or-test-1d2e3f")}
    for f in out.rglob("*"):
        if f.is_file():
            assert b"sk-test-7f3a9c1e5b" not in f.read_bytes() and b"sk-or-test-1d2e3f" not in f.read_bytes(), f
