import copy
import re

import pytest

from skydiscover.config import Config
from skydiscover.context_builder.default.builder import DefaultContextBuilder
from skydiscover.rubric_evolve import qrubric as Q
from skydiscover.search.base_database import Program

QS = [{"question": "What is owed?", "criteria": [{"name": "Amount", "assertion": "States the amount owed is 220", "weight": 9},
                                                 {"name": "Wrong law", "assertion": "Cites the repealed statute", "weight": -6}]}]


def setup():
    cfg = Config()
    cfg.rubric.enabled = True
    cfg.language = "text"
    v = Q.view(QS)
    d = v["definition"]
    m = {"combined_score": 0.5, "rubric_c1": 1.0, "rubric_c2": 0.0}
    fb = "\n".join(f"{k}. {c.name} [weight={c.weight}]\nScore: {m['rubric_' + k]:.2f}\nEvidence: ev {k}" for k, c in d.by_id.items())
    prog = lambda i: Program(id=f"p{i}", solution=f"answer {i}", language="text", metrics=dict(m),
                             artifacts={"feedback": fb, "diagnostic_evidence": {}}, metadata={"rubric_id": d.identifier})
    cb = DefaultContextBuilder(cfg)
    cb.set_system_context("rubric", d.render_for_generator())
    ctx = {"program_metrics": m, "other_context_programs": {"": [prog(2)]}, "previous_programs": [prog(3)], "rubric_id": d.identifier}
    return cb, v, prog(1), ctx


def test_l2_view_hides_assertions_and_scores():
    cb, v, cur, ctx = setup()
    plain = cb.build_prompt({"": cur}, copy.deepcopy(ctx))
    cb.question_views[v["definition"].identifier] = v
    p = cb.build_prompt({"": cur}, copy.deepcopy(ctx))
    text = p["system"] + p["user"]
    assert "States the amount owed is 220" not in text and "Evidence: " not in text
    assert not re.findall(r"rubric_c\d", p["user"])
    assert "- Q1: What is owed?" in p["system"] and "Q1: 1 of 1 requirements met; 1 error found" in p["user"]
    assert "combined_score" in p["user"] and "States the amount owed is 220" in plain["system"]
    after = cb.build_prompt({"": cur}, copy.deepcopy(ctx))
    assert after == p                                            # the full rubric text is restored after each prompt


def test_missing_view_raises_when_required():
    cb, v, cur, ctx = setup()
    cb.require_question_view = True
    with pytest.raises(ValueError):
        cb.build_prompt({"": cur}, copy.deepcopy(ctx))
