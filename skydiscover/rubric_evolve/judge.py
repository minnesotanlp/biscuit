"""Rubric judge: three properties (validity, specificity, coverage) and an overall score, read against reference
rubrics of other tasks and web background; joint scoring of single modifications (step 2) and of combinations
(step 3)."""
import json
import re
from typing import Optional

from skydiscover.rubric_evolve.prompts import load
from skydiscover.rubric_evolve.qrubric import describe, render_flat

KEYS = ("validity", "specificity", "coverage", "overall")
ANCHOR, JOINT, COMBO = load("judge_anchor_system"), load("judge_joint_system"), load("judge_combo_system")
OTHER_HEAD, BACKGROUND_HEAD = load("ref_other_head"), load("background_head")


def reference_parts(refs):
    ex = refs["examples"]
    background = BACKGROUND_HEAD + "\n\n".join(
        f'--- Source {i}: {k["title"]} ({k["url"]}) ---\n{k["text"]}' for i, k in enumerate(refs["background"], 1))
    if not ex:   # no reference rubrics: web background only
        return [background]
    block = "\n\n".join([OTHER_HEAD.format(n=len(ex))] + [
        f'--- Other task {i} ---\nTask:\n{e["task"]}\n\nExpert rubric:\n{e["rubric"]}' for i, e in enumerate(ex, 1)])
    return [block, background]


def _earlier(anchor):
    return "=== Your earlier scores for the current rubric ===\n" + json.dumps(
        {k: anchor[k] for k in KEYS} | {"main_problems": anchor["main_problems"]}, ensure_ascii=False)


def anchor_user(task_text, qs, refs):
    return "\n\n".join(reference_parts(refs) + ["=== Task under review ===\n" + task_text,
                                                "=== Candidate rubric ===\n" + render_flat(qs)])


def joint_user(task_text, qs, anchor, alternatives, refs):
    body = "\n\n".join(f"--- M{i} ---\n" + describe(qs, alt) for i, alt in enumerate(alternatives, 1))
    return "\n\n".join(reference_parts(refs) + [
        "=== Task under review ===\n" + task_text, "=== Current rubric ===\n" + render_flat(qs), _earlier(anchor),
        f"=== Proposed modifications ({len(alternatives)} alternatives, each applied alone) ===\n" + body])


def combo_user(task_text, qs, anchor, revisions, refs):
    # A revision can combine up to 8 modifications, so the judge also sees it in full.
    body = "\n\n".join(f"--- K{i} ---\n" + describe(qs, rev) + "\nRevised rubric in full:\n" + render_flat(rev)
                       for i, rev in enumerate(revisions, 1))
    return "\n\n".join(reference_parts(refs) + [
        "=== Task under review ===\n" + task_text, "=== Current rubric ===\n" + render_flat(qs), _earlier(anchor),
        f"=== Revised rubrics ({len(revisions)} alternatives) ===\n" + body])


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _on_scale(row):
    """The prompt's scales: properties 1-10, overall 0-100. A score off the scale counts as not scored."""
    return all(_number(row.get(k)) for k in KEYS) and all(
        (0 <= row[k] <= 100) if k == "overall" else (1 <= row[k] <= 10) for k in KEYS)


def parse_anchor(data) -> Optional[dict]:
    if not _on_scale(data):
        return None
    return {k: float(data[k]) for k in KEYS} | {"main_problems": str(data.get("main_problems", ""))[:3000]}


def parse_scores(data, prefix, n, text_key) -> Optional[dict]:
    out = {}
    if not isinstance(data.get("scores"), list):
        return None
    for s in data["scores"]:
        if not isinstance(s, dict) or not _on_scale(s):
            continue
        label = str(s.get("id"))
        if re.fullmatch(prefix + r"\d+", label) and 1 <= int(label[1:]) <= n:
            out[label] = {k: float(s[k]) for k in KEYS} | {text_key: str(s.get(text_key, ""))[:3000]}
    return out or None
