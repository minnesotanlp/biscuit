from skydiscover.rubric_evolve import places as P


def ans(i, total, scores, parent=None, text=None, it=None):
    return P.ScoredAnswer(id=f"a{i}", text=text or f"answer {i} " + "word " * (10 + i), iteration=i if it is None else it,
                          parent=parent, total=total, scores=scores, evidence={c: f"ev {c} {i}" for c in scores})


def test_kind2_everyone_passes_and_kind1_ties():
    A = [ans(i, 0.9 - 0.001 * i, {"c1": 1.0, "c2": float(i % 2)}) for i in range(8)]
    places, ctx = P.find_places(A, {"c1": 8, "c2": 5})
    kinds = [p.kind for p in places]
    assert kinds[0] == 1 and 2 in kinds
    assert next(p for p in places if p.kind == 2).criteria == ["c1"]
    assert len(P.top_tied(A)) >= 2


def test_kind4_big_change_no_score_change_and_kind5_gain():
    A = [ans(0, 0.5, {"c1": 0.0, "c2": 0.0}, text="alpha beta gamma delta " * 20),
         ans(1, 0.5, {"c1": 0.0, "c2": 0.0}, parent="a0", text="completely different words here " * 20),
         ans(2, 0.9, {"c1": 1.0, "c2": 0.0}, parent="a0", text="alpha beta gamma delta " * 20 + " plus one line")]
    places, _ = P.find_places(A, {"c1": 8, "c2": 5})
    kinds = {p.kind for p in places}
    assert 4 in kinds and 5 in kinds


def test_kind7_review_and_render_with_idmap():
    A = [ans(i, 0.5 + 0.01 * i, {"c1": float(i > 3), "c2": 1.0}) for i in range(8)]
    reviews = [{"criterion": "c1", "operation": "rewrite", "reason": "too broad", "expected_effect": "fewer pass", "after_iteration": 3}]
    places, ctx = P.find_places(A, {"c1": 6, "c2": 4}, reviews)
    seven = next(p for p in places if p.kind == 7)
    assert seven.info["n"] == 4 and seven.info["passed"] == 4
    answers_text, places_text, chosen, stats = P.render_materials(places, ctx, 6, {"c1": "c3", "c2": "c1"})
    assert "Criterion scores: c3=" in answers_text and "criterion c3 was rewritten" in places_text.lower()
    assert stats["answers"] >= 1 and chosen


def test_places_on_modified_criteria_are_not_rendered():
    A = [ans(i, 0.5 + 0.01 * i, {"c1": 1.0, "c2": 0.0}) for i in range(8)]
    places, ctx = P.find_places(A, {"c1": 6, "c2": 4})
    assert any(p.kind == 2 and p.criteria == ["c1"] for p in places)
    _, places_text, chosen, _ = P.render_materials(places, ctx, 6, {"c1": None, "c2": "c1"})
    assert all("c1" not in p.criteria for p in chosen)


def test_no_answers_no_places():
    assert P.find_places([], {"c1": 3}) == ([], None)
