"""Proposer: rubric modifications from the judge's review, the scored answers and the places located in them, and the
modification record."""
import re

from skydiscover.rubric_evolve.prompts import load
from skydiscover.rubric_evolve.qrubric import MAX_EVOLVED, apply, check_mod, criteria, qkey, render_ids, to_definition

SYSTEM = load("proposer_system")
MAX_MODS = 8
REVIEW_HEAD = ("=== Reviewer's main problems ===\nAn expert reviewer of rubrics scored the current rubric (without seeing "
               "any answers) and noted these main problems:\n")
ASK_REVIEW = ("Propose modifications that make the rubric better for this task. Address the reviewer's points where you "
              'agree; you may also find other problems. Use "review" as the source.')
ASK_PLACES = ("For each place, decide whether it reveals a real problem in the rubric and propose at most one modification "
              'for it, or none. You may also address the reviewer\'s points (source "review").')
AT_LIMIT = ("Size limit: the rubric has reached the limit of at most {n} criteria. A modification that adds criteria "
            "(add, split) is not accepted; use rewrite, reweight, merge or remove.")
RECORD_HEAD = ("Modifications proposed earlier for the criteria involved here, and the most recent ones that were not adopted. "
               "Do not propose a rejected modification again, and do not undo an adopted one without a new task-grounded reason.\n")


def user_message(task_text, qs, main_problems, *, answers_text=None, places_text=None, n_answers=0, record_text=""):
    parts = ["=== Task ===\n" + task_text, "=== Current rubric ===\n" + render_ids(qs), REVIEW_HEAD + main_problems]
    if len(criteria(qs)) >= MAX_EVOLVED:          # told only at the limit, so the limit does not become a target
        parts.insert(2, AT_LIMIT.format(n=MAX_EVOLVED))
    if answers_text is not None:
        parts.append("=== Answers from the search (scored with the current rubric) ===\n" + answers_text)
    if places_text is not None:
        parts.append(f"=== Places ===\nThese places were located by statistics over the {n_answers} answers scored with the "
                     "current rubric.\n\n" + places_text)
    if record_text:
        parts.append("=== Modification record ===\n" + RECORD_HEAD + record_text)
    parts.append(ASK_PLACES if places_text is not None else ASK_REVIEW)
    return "\n\n".join(parts)


def valid_mods(data, qs):
    """Keep the first MAX_MODS modifications that apply cleanly: one per place, a real change, a valid rubric."""
    n, nq = len(criteria(qs)), len(qs)
    valid, invalid, sources = [], [], set()
    for i, m in enumerate((data.get("modifications") or [])[:MAX_MODS]):
        if isinstance(m, dict):
            # an add may come without "targets" and a remove without "new_criteria" (models do send both)
            m = {**m, "targets": m.get("targets") or [], "new_criteria": m.get("new_criteria") or []}
        why = check_mod(m, n, nq) if isinstance(m, dict) else "format"
        src = str(m.get("source", "")).strip() if isinstance(m, dict) else ""
        if why is None and re.fullmatch(r"P\d+", src) and src in sources:
            why = "second modification for one place"
        if why is None:
            new = apply(qs, [m])
            if qkey(new) == qkey(qs):
                why = "no change"
            elif len(criteria(new)) > max(MAX_EVOLVED, n):
                why = "criterion limit"
            else:
                try:
                    to_definition(new)
                except ValueError:
                    why = "invalid rubric"
        if why:
            invalid.append({"index": i, "why": why, "mod": m})
            continue
        sources.add(src)
        valid.append(m)
    return valid, invalid
