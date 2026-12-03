from skydiscover.rubric_evolve import proposer as PR
from skydiscover.rubric_evolve import qrubric as Q
from skydiscover.rubric_evolve import record as R

QS = [{"question": "Q1?", "criteria": [{"name": "A", "assertion": "States A", "weight": 6},
                                       {"name": "B", "assertion": "Claims B", "weight": -4}]}]


def mod(op="rewrite", targets=("c1",), assertion="States A with reason", source="P1"):
    nc = [] if op == "remove" else [{"question": "", "name": "A", "assertion": assertion, "weight": 6}]
    return {"source": source, "operation": op, "targets": list(targets), "new_criteria": nc, "reason": "r", "expected_effect": "e"}


def test_valid_mods_filters():
    data = {"modifications": [mod(), mod(source="P1", assertion="Second for same place"), mod(targets=("c7",)),
                              mod(assertion="States A", source="P3"), mod(op="add", targets=(), assertion="Claims B", source="review"),
                              mod(op="remove", targets=("c2",), source="review"), "not a dict"]}
    data["modifications"][4]["new_criteria"][0]["question"] = "q1"
    valid, invalid = PR.valid_mods(data, QS)
    assert [m["operation"] for m in valid] == ["rewrite", "remove"]
    assert [x["why"] for x in invalid] == ["second modification for one place", "targets", "no change", "invalid rubric", "format"]


def test_valid_mods_keeps_at_most_eight():
    data = {"modifications": [mod(op="add", targets=(), assertion=f"Gives point {i}", source="review") for i in range(10)]}
    for m in data["modifications"]:
        m["new_criteria"][0]["question"] = "q1"
        m["new_criteria"][0]["name"] = m["new_criteria"][0]["assertion"]
    valid, _ = PR.valid_mods(data, QS)
    assert len(valid) == 8


def test_user_message_sections_and_record():
    e = R.entry("s12", 1, "M1", mod(), QS, None, -3.0, "hurts", False)
    text = R.render(R.relevant([e], {Q.text_key(QS[0]["criteria"][0])}))
    assert "rejected" in text and "before: [weight 6] A: States A" in text
    u = PR.user_message("TASK", QS, "vague", answers_text="--- A1 ---", places_text="--- P1 ---", n_answers=9, record_text=text)
    order = ["=== Task ===", "=== Current rubric ===", "=== Reviewer's main problems ===", "=== Answers from the search",
             "=== Places ===\nThese places were located by statistics over the 9 answers", "=== Modification record ===", "For each place"]
    assert [u.index(s) for s in order] == sorted(u.index(s) for s in order)
    u2 = PR.user_message("TASK", QS, "vague")
    assert u2.endswith('Use "review" as the source.') and "=== Places ===" not in u2


def test_add_without_targets_and_remove_without_new_criteria_are_valid():
    # Proposers do omit "targets" for adds; the stage must not fail with KeyError.
    add = mod(op="add", targets=(), assertion="Gives point X", source="review")
    add["new_criteria"][0]["question"] = "q1"
    del add["targets"]
    remove = mod(op="remove", targets=("c2",), source="P2")
    del remove["new_criteria"]
    valid, invalid = PR.valid_mods({"modifications": [add, remove]}, QS)
    assert [m["operation"] for m in valid] == ["add", "remove"] and invalid == []
    assert valid[0]["targets"] == [] and valid[1]["new_criteria"] == []
    e = R.entry("s12", 1, "M1", valid[0], QS, None, 1.0, "", True)
    assert e["before"] == [] and Q.criteria(Q.apply(QS, valid))[-1]["assertion"] == "Gives point X"


def _sized(n):
    return [{"question": "Q1?", "criteria": [{"name": f"N{i}", "assertion": f"States point {i}", "weight": 3} for i in range(n)]}]


def test_rubric_size_limit_rejects_growth_beyond_thirty():
    add = mod(op="add", targets=(), assertion="Gives a new point", source="review")
    add["new_criteria"][0]["question"] = "q1"
    split = {"source": "P1", "operation": "split", "targets": ["c1"], "reason": "r", "expected_effect": "e",
             "new_criteria": [{"question": "", "name": "S1", "assertion": "States half one", "weight": 3},
                              {"question": "", "name": "S2", "assertion": "States half two", "weight": 3}]}
    rewrite = {**split, "source": "P2", "operation": "rewrite", "new_criteria": split["new_criteria"][:1]}
    valid, invalid = PR.valid_mods({"modifications": [add, split, rewrite]}, _sized(30))
    assert [m["operation"] for m in valid] == ["rewrite"] and [x["why"] for x in invalid] == ["criterion limit"] * 2
    valid, _ = PR.valid_mods({"modifications": [add]}, _sized(29))
    assert len(valid) == 1


def test_proposer_is_told_about_the_limit_only_at_the_limit():
    assert "at most 30 criteria" in PR.user_message("TASK", _sized(30), "p")
    assert "at most 30" not in PR.user_message("TASK", _sized(29), "p")


def test_unscored_modification_is_not_called_rejected():
    e = R.entry("s12", 1, "M1", mod(), QS, None, None, "", False)
    text = R.render([e])
    assert "not scored" in text and "rejected" not in text


def test_places_header_counts_answers_scored_with_current_rubric():
    u = PR.user_message("TASK", QS, "vague", answers_text="--- A1 ---", places_text="--- P1 ---", n_answers=9)
    assert "over the 9 answers scored with the current rubric" in u and "so far" not in u


def test_reviews_pick_adopted_new_criteria():
    e = R.entry("s12", 1, "M1", mod(), QS, None, 2.0, "helps", True)
    e["selected"] = True
    new = Q.apply(QS, [mod()])
    assert R.reviews([e], "s12", new, 12) == [{"criterion": "c1", "operation": "rewrite", "reason": "r",
                                                "expected_effect": "e", "after_iteration": 12}]
    assert R.reviews([e], "s24", new, 12) == []
