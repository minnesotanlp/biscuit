from skydiscover.rubric_evolve import references as RF

EXAMPLES = [{"source": f"t{i}", "task": f"task {i}", "rubric": f"- criterion {i}"} for i in range(1, 6)]
BACKGROUND = [{"title": "S", "url": "u", "text": "body"}]


def test_r0_reference_layout_puts_rubrics_before_background():
    text = RF.r0_refs({"examples": EXAMPLES, "background": BACKGROUND})
    assert text.index("--- Other task 5 ---") < text.index("--- Source 1: S (u) ---") and text.endswith("body\n\n")


def test_r0_reference_layout_without_rubrics_keeps_background():
    text = RF.r0_refs({"examples": [], "background": BACKGROUND})
    assert "Other task" not in text and "--- Source 1: S (u) ---\nbody" in text


def page(url, text, score=0.9, query="security deposit deductions"):
    return {"url": url, "title": url, "score": score, "raw_content": text, "query": query}


def test_background_selection_drops_short_pages_and_benchmark_copies():
    task = "My landlord kept my whole security deposit for normal wear and tear. What can I do? " * 3
    good = ("Security deposit deductions are limited by statute. " * 20 + "\n\n") * 3
    responses = [{"query": "security deposit deductions", "status": 200, "body": {"results": [
        page("https://a.example/law", good),
        page("https://b.example/short", "too short"),
        page("https://c.example/copy", task * 10 + good),
        page("https://d.example/bench", "HealthBench " + good),
    ]}}]
    out = RF.select_background(task, responses)
    assert [k["url"] for k in out["kept"]] == ["https://a.example/law"]
    assert {d["why"] for d in out["dropped"]} == {"too short", "benchmark copy"}
