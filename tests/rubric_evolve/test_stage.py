import asyncio

from skydiscover.rubric_evolve import places as P
from skydiscover.rubric_evolve import qrubric as Q
from skydiscover.rubric_evolve import stage as S

QS = [{"question": "Q1?", "criteria": [{"name": "A", "assertion": "States A", "weight": 6},
                                       {"name": "B", "assertion": "Claims B", "weight": -4}]}]
REFS = {"examples": [], "background": []}
ANSWERS = [P.ScoredAnswer(f"a{i}", f"text {i} " + "w " * (5 + i), i, None, 0.9 - 0.05 * i,
                          {"c1": 1.0, "c2": float(i % 2)}, {"c1": "ev", "c2": "ev"}) for i in range(8)]


def anchor(overall, problems="p"):
    return {"validity": 5, "specificity": 5, "coverage": 5, "overall": overall, "main_problems": problems}


def scores(prefix, values, key):
    return {"scores": [{"id": f"{prefix}{i}", key: "t", "validity": 5, "specificity": 5, "coverage": 5, "overall": v}
                       for i, v in enumerate(values, 1) if v is not None]}


class FakeCalls:
    def __init__(self, script):
        self.script, self.keys, self.users = script, [], []

    async def ask(self, key, system, user):
        self.keys.append(key)
        self.users.append(user)
        role = key.split("/")[0]
        return {"status": "ok", "data": self.script[role].pop(0), "job": key}


REWRITE = {"source": "P2", "operation": "rewrite", "targets": ["c1"], "reason": "r", "expected_effect": "e",
           "new_criteria": [{"question": "", "name": "A", "assertion": "States A with its reason", "weight": 6}]}
ADD = {"source": "review", "operation": "add", "targets": [], "reason": "r", "expected_effect": "e",
       "new_criteria": [{"question": "q1", "name": "C", "assertion": "Gives C", "weight": 3}]}


def run(script, answers=ANSWERS, cfg=S.StageConfig()):
    calls = FakeCalls(script)
    out = asyncio.run(S.StageEngine(calls, "TASK", REFS, cfg).run("s12", QS, answers, []))
    return out, calls


def test_combo_wins_then_proposer_stops():
    out, calls = run({"evolve_anchor": [anchor(60)], "evolve_propose": [{"modifications": [REWRITE, ADD]}, {"modifications": []}],
                      "evolve_joint": [scores("M", [62, 61], "effect")], "evolve_combo": [scores("K", [65, 61, 62], "main_problems")]})
    assert [k.split("/")[0] for k in calls.keys] == ["evolve_anchor", "evolve_propose", "evolve_joint", "evolve_combo", "evolve_propose"]
    assert out["score"] == 65 and len(Q.criteria(out["selected"])) == 3
    assert [e["selected"] for e in out["record"]] == [True, True] and len(out["versions"]) == 1
    assert out["iterations"][-1]["stop"] == "no_modifications"
    assert "=== Places ===" in calls.users[1]                    # first iteration shows places with answers


def test_missing_judge_label_and_single_winner_without_combo_reanchors():
    three = [REWRITE, ADD, {**ADD, "new_criteria": [{"question": "q1", "name": "D", "assertion": "Gives D", "weight": 2}]}]
    out, calls = run({"evolve_anchor": [anchor(60)], "evolve_propose": [{"modifications": three}, {"modifications": []}],
                      "evolve_joint": [scores("M", [61, None, 70], "effect")],
                      "evolve_combo": [scores("K", [64], "main_problems")],
                      "evolve_reanchor": [anchor(68, "after M3")]})
    assert out["iterations"][0]["adoptable"] == ["M1", "M3"]
    assert Q.criteria(out["selected"])[-1]["name"] == "D" and out["score"] == 68
    assert "evolve_reanchor" in [k.split("/")[0] for k in calls.keys]
    assert "after M3" in calls.users[-1]                         # next proposer sees the re-anchored problems


def test_no_better_candidate_keeps_current():
    out, _ = run({"evolve_anchor": [anchor(60)], "evolve_propose": [{"modifications": [REWRITE]}],
                  "evolve_joint": [scores("M", [55], "effect")]})
    assert out["selected"] == QS and out["iterations"][0]["stop"] == "no_better" and out["record"][0]["adoptable"] is False


def test_overlapping_adoptable_modifications_keep_higher_delta():
    other = {**REWRITE, "source": "P3", "new_criteria": [{"question": "", "name": "A", "assertion": "States A precisely", "weight": 6}]}
    out, _ = run({"evolve_anchor": [anchor(60)], "evolve_propose": [{"modifications": [REWRITE, other]}, {"modifications": []}],
                  "evolve_joint": [scores("M", [61, 63], "effect")], "evolve_combo": [scores("K", [63], "main_problems")]})
    assert out["iterations"][0]["adoptable"] == ["M2"]


def test_combination_that_is_not_a_valid_rubric_is_never_built():
    # each add is valid alone, but together they repeat one assertion (descriptions must be unique)
    one = {**ADD, "new_criteria": [{"question": "q1", "name": "C", "assertion": "Gives C", "weight": 3}]}
    two = {**ADD, "new_criteria": [{"question": "q1", "name": "C again", "assertion": "Gives C", "weight": 4}]}
    out, calls = run({"evolve_anchor": [anchor(60)], "evolve_propose": [{"modifications": [one, two]}, {"modifications": []}],
                      "evolve_joint": [scores("M", [61, 62], "effect")], "evolve_combo": [scores("K", [63, 61], "main_problems")]})
    Q.to_definition(out["selected"])                             # the selected rubric must be valid
    assert "--- K3 ---" not in calls.users[3]                    # only the two single versions were sent to step 3


def test_combination_above_the_size_limit_is_never_built():
    # at 29 criteria each add is valid alone (30), but both together would make 31
    big = [{"question": "Q1?", "criteria": [{"name": f"N{i}", "assertion": f"States point {i}", "weight": 3} for i in range(29)]}]
    answers = [P.ScoredAnswer(f"a{i}", f"text {i} " + "w " * (5 + i), i, None, 0.9 - 0.05 * i,
                              {f"c{k}": 1.0 for k in range(1, 30)}, {f"c{k}": "ev" for k in range(1, 30)}) for i in range(8)]
    two = {**ADD, "new_criteria": [{"question": "q1", "name": "D", "assertion": "Gives D", "weight": 4}]}
    calls = FakeCalls({"evolve_anchor": [anchor(60)], "evolve_propose": [{"modifications": [ADD, two]}, {"modifications": []}],
                       "evolve_joint": [scores("M", [61, 62], "effect")], "evolve_combo": [scores("K", [63, 61], "main_problems")]})
    out = asyncio.run(S.StageEngine(calls, "TASK", REFS, S.StageConfig()).run("s12", big, answers, []))
    assert len(Q.criteria(out["selected"])) == 30
    assert "--- K3 ---" not in calls.users[3] and out["iterations"][0]["over_limit_combos"] == [["M1", "M2"]]


def test_no_combination_call_when_every_combination_is_skipped():
    # at 29 criteria, three adds: every set of two or three is above 30, so step 3 has nothing to score
    big = [{"question": "Q1?", "criteria": [{"name": f"N{i}", "assertion": f"States point {i}", "weight": 3} for i in range(29)]}]
    answers = [P.ScoredAnswer(f"a{i}", f"text {i} " + "w " * (5 + i), i, None, 0.9 - 0.05 * i,
                              {f"c{k}": 1.0 for k in range(1, 30)}, {f"c{k}": "ev" for k in range(1, 30)}) for i in range(8)]
    adds = [{**ADD, "new_criteria": [{"question": "q1", "name": x, "assertion": f"Gives {x}", "weight": 4}]} for x in "DEF"]
    calls = FakeCalls({"evolve_anchor": [anchor(60)], "evolve_reanchor": [anchor(63)],
                       "evolve_propose": [{"modifications": adds}, {"modifications": []}],
                       "evolve_joint": [scores("M", [61, 62, 61], "effect")]})
    out = asyncio.run(S.StageEngine(calls, "TASK", REFS, S.StageConfig()).run("s12", big, answers, []))
    assert not any(k.startswith("evolve_combo") for k in calls.keys)
    assert out["iterations"][0]["selected"] == "M2" and len(Q.criteria(out["selected"])) == 30 and out["score"] == 63


def test_zero_places_skip_without_calls():
    flat = [P.ScoredAnswer("a0", "only", 0, None, 0.5, {"c1": 0.0, "c2": 0.0}, {"c1": "", "c2": ""})]   # passing c2 would be a kind-2 place
    out, calls = run({}, answers=flat)
    assert out["status"] == "skipped_no_places" and calls.keys == []
