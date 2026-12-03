from skydiscover.rubric_evolve import prompts

NAMES = ["judge_anchor_system", "judge_joint_system", "judge_combo_system", "r0_write_system", "r0_audit_system",
         "proposer_system", "ref_other_head", "r0_ref_head", "background_head", "l2_note"]


def test_all_prompts_load_and_match_manifest():
    for name in NAMES:
        assert prompts.load(name).strip()


def test_prompt_contents():
    anchor = prompts.load("judge_anchor_system")
    assert "on three properties" in anchor and "non_redundancy" not in anchor
    assert "Contested points" not in anchor                      # the judge prompt has no contested-points rule
    assert "8. Contested points." in prompts.load("r0_write_system")
    assert '"basis": "task|standard|material"' in prompts.load("r0_write_system")
    proposer = prompts.load("proposer_system")
    assert "9. Do not weaken or remove a requirement" in proposer and "At most 8 modifications." in proposer
    combo = prompts.load("judge_combo_system")
    assert '"id": "K1", "main_problems"' in combo and "applied ALONE" not in combo
    assert "{n}" in prompts.load("ref_other_head") and "{n}" in prompts.load("r0_ref_head")


def test_edited_prompt_is_refused(tmp_path, monkeypatch):
    for f in prompts.DIR.iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    (tmp_path / "l2_note.txt").write_text("edited")
    monkeypatch.setattr(prompts, "DIR", tmp_path)
    try:
        prompts.load("l2_note")
    except ValueError:
        return
    raise AssertionError("edited prompt was accepted")
