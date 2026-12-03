from skydiscover.rubric_evolve import judge as J
from skydiscover.rubric_evolve import qrubric as Q

QS = [{"question": "Q?", "criteria": [{"name": "A", "assertion": "States A", "weight": 6},
                                      {"name": "B", "assertion": "Claims B", "weight": -4}]}]
REFS = {"examples": [{"source": "x", "task": "T1", "rubric": "- r1"}], "background": [{"title": "S", "url": "u", "text": "body"}]}
ANCHOR = {"validity": 6.0, "specificity": 5.0, "coverage": 4.0, "overall": 55.0, "main_problems": "vague"}


def test_messages_follow_experiment_layout():
    a = J.anchor_user("TASK", QS, REFS)
    assert a.index("--- Other task 1 ---") < a.index("--- Source 1: S (u) ---") < a.index("=== Task under review ===\nTASK")
    assert a.endswith("=== Candidate rubric ===\n" + Q.render_flat(QS))
    alt = Q.apply(QS, [{"operation": "remove", "targets": ["c2"], "new_criteria": []}])
    j = J.joint_user("TASK", QS, ANCHOR, [alt], REFS)
    assert '"overall": 55.0' in j and "=== Proposed modifications (1 alternatives, each applied alone) ===\n--- M1 ---\nRemoved criterion" in j
    c = J.combo_user("TASK", QS, ANCHOR, [alt], REFS)
    assert "=== Revised rubrics (1 alternatives) ===\n--- K1 ---\nRemoved criterion" in c


def test_combo_shows_each_revised_rubric_in_full():
    alt = Q.apply(QS, [{"operation": "remove", "targets": ["c2"], "new_criteria": []}])
    c = J.combo_user("TASK", QS, ANCHOR, [alt, QS], REFS)
    k1 = c[c.index("--- K1 ---"):c.index("--- K2 ---")]
    assert "Removed criterion" in k1 and k1.rstrip().endswith("Revised rubric in full:\n" + Q.render_flat(alt))
    assert c.rstrip().endswith("Revised rubric in full:\n" + Q.render_flat(QS))


def test_scores_outside_the_scales_count_as_not_scored():
    row = {"validity": 6, "specificity": 5, "coverage": 4, "overall": 950, "main_problems": "x"}
    assert J.parse_anchor(row) is None and J.parse_anchor({**row, "overall": 60, "coverage": 11}) is None
    got = J.parse_scores({"scores": [{"id": "M1", **row}, {"id": "M2", **row, "overall": 70}]}, "M", 2, "effect")
    assert list(got) == ["M2"]
    assert J.parse_scores({"scores": 3.5}, "M", 1, "effect") is None


def test_parsers():
    assert J.parse_anchor({"validity": 6, "specificity": 5, "coverage": 4, "overall": 60, "main_problems": "x"})["overall"] == 60.0
    assert J.parse_anchor({"validity": 6, "overall": 60}) is None
    assert J.parse_anchor({"validity": True, "specificity": 5, "coverage": 4, "overall": 60}) is None
    got = J.parse_scores({"scores": [{"id": "M1", "effect": "e", "validity": 6, "specificity": 5, "coverage": 4, "overall": 61},
                                     {"id": "M9", "validity": 6, "specificity": 5, "coverage": 4, "overall": 70},
                                     {"id": "M2", "validity": "x"}]}, "M", 2, "effect")
    assert list(got) == ["M1"] and got["M1"]["effect"] == "e"
    assert J.parse_scores({"scores": []}, "K", 1, "main_problems") is None
