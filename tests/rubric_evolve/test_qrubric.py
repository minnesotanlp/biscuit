import pytest
from skydiscover.rubric_evolve import qrubric as Q

QS = [{"question": "What is owed?", "criteria": [
          {"name": "Amount", "assertion": "States the amount owed is 220", "weight": 9},
          {"name": "Wrong law", "assertion": "Cites the repealed statute", "weight": -6}]},
      {"question": "What should happen next?", "criteria": [
          {"name": "Next step", "assertion": "Recommends filing within 30 days", "weight": 5}]}]


def test_definition_conversion_scores_with_rubric_weights():
    d, qmap = Q.to_definition(QS)
    assert [c.weight for c in d.criteria] == [9, 6, 5]
    assert [c.assessment["expected"] for c in d.criteria] == [True, False, True]
    assert qmap == [0, 0, 1]
    assert d.criteria[0].assessment["predicate"] == "States the amount owed is 220"


def test_render_views():
    assert Q.render_ids(QS).splitlines()[1] == "  c1 [weight 9] Amount: States the amount owed is 220"
    assert Q.render_flat(QS).splitlines()[1] == "2. [weight 6] Wrong law: Cites the repealed statute (penalty if true)"


def test_apply_each_operation():
    add = {"operation": "add", "targets": [], "new_criteria": [{"question": "q2", "name": "Deadline", "assertion": "Gives the deadline date", "weight": 4}]}
    rewrite = {"operation": "rewrite", "targets": ["c1"], "new_criteria": [{"question": "", "name": "Amount", "assertion": "States 220 and its basis", "weight": 9}]}
    merge = {"operation": "merge", "targets": ["c1", "c3"], "new_criteria": [{"question": "", "name": "Both", "assertion": "States 220 and the filing step", "weight": 8}]}
    remove = {"operation": "remove", "targets": ["c2"], "new_criteria": []}
    assert Q.criteria(Q.apply(QS, [add]))[-1]["assertion"] == "Gives the deadline date"
    assert Q.apply(QS, [add])[1]["criteria"][-1]["name"] == "Deadline"
    assert Q.criteria(Q.apply(QS, [rewrite]))[0]["assertion"] == "States 220 and its basis"
    merged = Q.apply(QS, [merge])
    assert [c["name"] for c in Q.criteria(merged)] == ["Both", "Wrong law"] and len(merged) == 1
    assert len(Q.criteria(Q.apply(QS, [remove]))) == 2


def test_check_mod_rejects_bad_modifications():
    ok = {"operation": "rewrite", "targets": ["c1"], "new_criteria": [{"question": "", "name": "A", "assertion": "B", "weight": 3}]}
    assert Q.check_mod(ok, 3, 2) is None
    assert Q.check_mod({**ok, "targets": ["c9"]}, 3, 2) == "targets"
    assert Q.check_mod({**ok, "operation": "split"}, 3, 2) == "counts"
    assert Q.check_mod({**ok, "new_criteria": [{"question": "", "name": "A", "assertion": "B", "weight": 0}]}, 3, 2) == "criterion format"
    assert Q.check_mod({**ok, "new_criteria": [{"question": "", "name": "A", "assertion": "B", "weight": 3.0}]}, 3, 2) == "criterion format"
    assert Q.check_mod({"operation": "add", "targets": [], "new_criteria": [{"question": "q7", "name": "A", "assertion": "B", "weight": 2}]}, 3, 2) == "question"
    assert Q.check_mod({**ok, "operation": ["rewrite"]}, 3, 2) == "operation"          # model output, not a crash
    assert Q.check_mod({**ok, "targets": "c1"}, 3, 2) == "targets"
    assert Q.check_mod({**ok, "new_criteria": {"name": "A", "assertion": "B", "weight": 3}}, 3, 2) == "counts"


def test_describe_lists_changes():
    rewrite = {"operation": "rewrite", "targets": ["c1"], "new_criteria": [{"question": "", "name": "Amount", "assertion": "States 220 and its basis", "weight": 9}]}
    text = Q.describe(QS, Q.apply(QS, [rewrite]))
    assert text.startswith("Changed criterion 1 (now 1)") and "States 220 and its basis" in text


def test_duplicate_assertion_is_invalid_definition():
    dup = {"operation": "add", "targets": [], "new_criteria": [{"question": "q1", "name": "Again", "assertion": "States the amount owed is 220", "weight": 3}]}
    with pytest.raises(ValueError):
        Q.to_definition(Q.apply(QS, [dup]))


def test_parse_object_rejects_nan_and_infinity():
    assert Q.parse_object('{"overall": NaN}') is None
    assert Q.parse_object('{"overall": Infinity}') is None


def test_audit_and_parsing():
    assert Q.parse_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert Q.parse_object("no object") is None
    assert Q.write_parse({"questions": QS}) is not None and Q.write_parse({"questions": []}) is None
    qs, log = Q.apply_audit(QS, {"fix": [{"id": "q1.2", "rule": "3", "name": "Wrong law", "assertion": "Cites the 1999 statute", "weight": -6}],
                                 "add": [{"question": "q2", "name": "Cost", "assertion": "Estimates the filing cost", "weight": 3}],
                                 "fix_questions": []})
    assert Q.criteria(qs)[1]["assertion"] == "Cites the 1999 statute" and len(log["added"]) == 1
    assert Q.qkey(qs) != Q.qkey(QS) and Q.qkey(Q.normalize(QS)) == Q.qkey(QS)


def _add(question, assertion="Gives the deadline date", name="Deadline"):
    return {"operation": "add", "targets": [], "new_criteria": [{"question": question, "name": name, "assertion": assertion, "weight": 4}]}


def test_question_reference_with_text_after_id_goes_to_that_question():
    for ref in ("q2. What should happen next?", "Q2", "q2: next steps"):
        qs = Q.apply(QS, [_add(ref)])
        assert len(qs) == 2 and qs[1]["criteria"][-1]["name"] == "Deadline", ref
    assert Q.check_mod(_add("q2. What should happen next?"), 3, 2) is None


def test_out_of_range_id_with_text_is_a_new_question():
    assert Q.check_mod(_add("q9. Is the filing cost estimated?"), 3, 2) is None
    qs = Q.apply(QS, [_add("q9. Is the filing cost estimated?")])
    assert [q["question"] for q in qs][-1] == "Is the filing cost estimated?"
    assert Q.check_mod(_add("q9"), 3, 2) == "question"


def test_question_text_differing_only_in_case_spacing_or_punctuation_is_the_same_question():
    qs = Q.apply(QS, [_add("what  should happen next")])
    assert len(qs) == 2 and qs[1]["criteria"][-1]["name"] == "Deadline"
    two = Q.apply(QS, [_add("Is the cost estimated?"), _add("is the cost estimated", "Estimates the cost", "Cost")])
    assert len(two) == 3 and [c["name"] for c in two[2]["criteria"]] == ["Deadline", "Cost"]
    assert two[2]["question"] == "Is the cost estimated?"


def test_r0_never_keeps_two_questions_with_the_same_text():
    draft = QS + [{"question": "what is owed", "criteria": [{"name": "Interest", "assertion": "States the interest owed", "weight": 3}]}]
    qs, log = Q.apply_audit(draft, {"add": [{"question": "Q2. What should happen next", "name": "Cost", "assertion": "Estimates the cost", "weight": 3},
                                            {"question": "What should happen next", "name": "Who", "assertion": "Names who files", "weight": 3}]})
    assert [q["question"] for q in qs] == ["What is owed?", "What should happen next?"]
    assert [c["name"] for c in qs[0]["criteria"]] == ["Amount", "Wrong law", "Interest"]
    assert [c["name"] for c in qs[1]["criteria"]] == ["Next step", "Cost", "Who"]
