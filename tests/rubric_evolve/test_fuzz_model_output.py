"""Model replies with missing, extra or mistyped fields never crash a stage or R0 preparation.

These tests feed every model-facing parser and the code behind it random replies that pass the first format check but are malformed further down.
"""
import asyncio
import copy
import random

import pytest

from skydiscover.rubric_evolve import qrubric as Q
from skydiscover.rubric_evolve import stage as S
from tests.rubric_evolve.test_stage import ANSWERS, QS, REFS

JUNK = [None, 0, 3, -2, 2.5, True, "", "x", "c1", "q1", "M1", "K1", [], ["c1"], ["c1", "c2"], {}, {"a": 1}, [{"a": 1}]]


def junk(rng):
    return copy.deepcopy(rng.choice(JUNK))


def maybe(rng, good, p=0.7):
    return good if rng.random() < p else junk(rng)


def thin(rng, d, keep=0.85):
    return {k: v for k, v in d.items() if rng.random() < keep}


def crit(rng, p=0.7, keep=0.85):
    return thin(rng, {"question": maybe(rng, rng.choice(["", "q1", "q2", "Q1", "q9. A new issue?", "A new issue?", "q1?"]), p),
                      "name": maybe(rng, rng.choice(["A", "B", "New", "C"]), p),
                      "assertion": maybe(rng, rng.choice(["States A", "Claims B", "Gives C", "States D precisely", "Gives E"]), p),
                      "weight": maybe(rng, rng.choice([6, -4, 3, 10, -10, 11, 0, 5]), p)}, keep)


def mod(rng, p=0.7, keep=0.85):
    m = thin(rng, {"source": maybe(rng, rng.choice(["P1", "P2", "P3", "review", "P9"]), p),
                   "operation": maybe(rng, rng.choice(list(Q.NEED) + ["delete"]), p),
                   "targets": maybe(rng, rng.choice([[], ["c1"], ["c2"], ["c1", "c2"], ["c3"], ["c1", "c1"]]), p),
                   "new_criteria": maybe(rng, [crit(rng, p, keep) for _ in range(rng.choice([0, 1, 1, 2]))], p),
                   "reason": maybe(rng, "r", p), "expected_effect": maybe(rng, "e", p)}, keep)
    return m if rng.random() < 0.9 else junk(rng)


def scores(rng, prefix, key, p=0.7, keep=0.85):
    rows = [thin(rng, {"id": maybe(rng, f"{prefix}{rng.randint(1, 4)}", p), key: maybe(rng, "t", p),
                       **{k: maybe(rng, rng.randint(1, 10), p) for k in ("validity", "specificity", "coverage")},
                       "overall": maybe(rng, rng.randint(0, 100), p)}, keep) for _ in range(rng.randint(0, 5))]
    return {"scores": maybe(rng, rows, max(p, 0.85))}


def anchor(rng, p=0.9, keep=0.85):
    return thin(rng, {**{k: maybe(rng, rng.randint(1, 10), p) for k in ("validity", "specificity", "coverage")},
                      "overall": maybe(rng, rng.randint(0, 100), p), "main_problems": maybe(rng, "p", p)}, keep)


class RandomCalls:
    """p: chance a field is well-formed; keep: chance a key is present. Low values test the format checks, high values
    let malformed details reach combination, selection and re-anchoring."""

    def __init__(self, rng, p=0.7, keep=0.85):
        self.rng, self.p, self.keep = rng, p, keep

    async def ask(self, key, system, user):
        role = key.split("/")[0]
        rng, p, keep = self.rng, self.p, self.keep
        if role in ("evolve_anchor", "evolve_reanchor"):
            data = anchor(rng, max(p, 0.9), keep)
        elif role == "evolve_propose":
            data = {"modifications": [mod(rng, p, keep) for _ in range(rng.randint(0, 9))]}
        elif role == "evolve_joint":
            data = scores(rng, "M", "effect", p, keep)
        else:
            data = scores(rng, "K", "main_problems", p, keep)
        return {"status": "ok", "data": data, "job": key}


@pytest.mark.parametrize("seed,p,keep", [(s, 0.7, 0.85) for s in range(300)] + [(s, 0.97, 0.97) for s in range(300)])
def test_stage_survives_malformed_replies(seed, p, keep):
    out = asyncio.run(S.StageEngine(RandomCalls(random.Random(seed), p, keep), "TASK", REFS, S.StageConfig()).run(
        "s12", QS, ANSWERS, []))
    assert out["status"] in ("complete", "judge_unavailable", "skipped_no_places")
    Q.to_definition(out["selected"])                                      # the stage hands back a valid rubric
    for v in out["versions"]:
        Q.to_definition(v)


def r0_reply(rng):
    qs = [{"question": maybe(rng, rng.choice(["What is owed?", "what is owed", "Next step?"]), 0.9),
           "criteria": maybe(rng, [crit(rng) for _ in range(rng.randint(1, 3))], 0.9)} for _ in range(rng.randint(1, 3))]
    return {"questions": maybe(rng, qs, 0.9)}


def audit_reply(rng):
    fix = [thin(rng, {"id": maybe(rng, rng.choice(["q1.1", "q1.2", "q2.1", "q9.9"])), "rule": "3",
                      "name": maybe(rng, "A"), "assertion": maybe(rng, rng.choice(["States A", "Claims B", "States E"])),
                      "weight": maybe(rng, rng.choice([5, -5, 0]))}) for _ in range(rng.randint(0, 3))]
    add = [thin(rng, {"question": maybe(rng, rng.choice(["q1", "Q2", "q2. Next step?", "next step", "New?"])),
                      "name": maybe(rng, "N"), "assertion": maybe(rng, rng.choice(["Gives F", "States A", "Claims B"])),
                      "weight": maybe(rng, rng.choice([4, -4]))}) for _ in range(rng.randint(0, 3))]
    fq = [thin(rng, {"id": maybe(rng, rng.choice(["q1", "q2", "q7"])), "question": maybe(rng, rng.choice(["Next step?", "Renamed?"]))})
          for _ in range(rng.randint(0, 2))]
    return {k: maybe(rng, [maybe(rng, x, 0.9) for x in v], 0.9) for k, v in (("fix", fix), ("add", add), ("fix_questions", fq))}


DRAFT = [{"question": "What is owed?", "criteria": [{"name": "A", "assertion": "States A", "weight": 6, "basis": "task"},
                                                    {"name": "B", "assertion": "Claims B", "weight": -4}]},
         {"question": "Next step?", "criteria": [{"name": "C", "assertion": "Gives C", "weight": 3}]}]


@pytest.mark.parametrize("seed", range(300))
def test_r0_write_survives_malformed_replies(seed):
    draft = Q.write_parse(r0_reply(random.Random(seed)))
    if draft is not None:                                                  # otherwise rejected, and the call is retried
        Q.render_draft(draft["questions"])
        Q.to_definition(Q.apply_audit(draft["questions"], {})[0])


@pytest.mark.parametrize("seed", range(300))
def test_r0_audit_survives_malformed_replies(seed):
    au = Q.audit_parse(audit_reply(random.Random(seed)))
    final, log = Q.apply_audit(DRAFT, au or {})
    Q.to_definition(final)                                                 # the R0 saved for the run is valid
