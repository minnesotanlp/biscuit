"""The run sends the recorded reference requests and gives the recorded ranking.

The fixtures hold, for a made-up task (synthetic.py) and the scripted model in fake_model.py, run for 8 generations
with a rubric stage every 2: each call's role and the hash of its model settings, system prompt and messages, in
order, and the final ranking."""
import asyncio
import hashlib
import json
import uuid
from pathlib import Path

import pytest

from biscuit.config import BACKBONES, build_config
from biscuit.engine import Plan, evolve
from biscuit.task import Task
from skydiscover.llm.llm_pool import LLMPool
from tests.biscuit import fake_model, synthetic as Y

FIXTURES = Path(__file__).parent / "fixtures"
KEYS = {"deepseek": "sk-test-7f3a9c1e5b", "gpt-oss-120b": "sk-or-test-1d2e3f"}


@pytest.mark.parametrize("backbone", ["deepseek", "gpt-oss-120b"])
def test_same_requests_and_ranking_as_recorded(tmp_path, monkeypatch, backbone):
    trace = []
    monkeypatch.setattr(LLMPool, "generate", fake_model.make(trace))
    monkeypatch.setattr(uuid, "uuid4", fake_model.counting_uuid4())
    task = Task(id=Y.TID, messages=Y.MESSAGES, reference_rubrics=Y.REFS["examples"], background=Y.REFS["background"],
                queries=Y.REFS["queries"], rubric=Y.QS, initial_answer=Y.INITIAL_ANSWER)
    cfg = build_config(task.messages, KEYS[backbone], backbone=BACKBONES[backbone], generations=8)
    result = asyncio.run(evolve(task, cfg, task.rubric, task.initial_answer, tmp_path, keys=(KEYS[backbone],),
                                plan=Plan(8, 2, 2), concurrency=1))
    assert result["status"] == "complete", result
    golden = json.loads((FIXTURES / f"golden_{backbone}.json").read_text())
    calls = [[c["role"], hashlib.sha256(fake_model.request_key(c).encode()).hexdigest()] for c in trace]
    assert [c[0] for c in calls] == [c[0] for c in golden["calls"]]
    assert calls == golden["calls"]
    ranking = json.loads((tmp_path / "ranking.json").read_text())
    assert [[r["sha256"], r["score"], r["birth_iteration"]] for r in ranking] == golden["final"]
    assert (tmp_path / "top1.md").read_text() and json.loads((tmp_path / "final_rubric.json").read_text())
