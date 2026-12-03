"""Modification record: every proposed modification, adopted or not; shown to the proposer only."""
from skydiscover.rubric_evolve.qrubric import crit_line, criteria, text_key


def entry(stage, iteration, label, mod, qs_before, place, delta, judge_effect, adoptable):
    cur = criteria(qs_before)
    return {"stage": stage, "iteration": iteration, "label": label, "source": str(mod.get("source", "")),
            "place_kind": place.kind if place else None, "operation": mod["operation"],
            "before": [dict(cur[int(t[1:]) - 1]) for t in mod["targets"]],
            "after": [{k: c[k] for k in ("name", "assertion", "weight")} for c in mod.get("new_criteria") or []],
            "answers": list(place.answers) if place else [], "reason": str(mod.get("reason", ""))[:1500],
            "expected_effect": str(mod.get("expected_effect", ""))[:1500], "delta": delta,
            "judge_effect": (judge_effect or "")[:1500], "adoptable": bool(adoptable), "selected": False}


def relevant(entries, texts, last_rejected=5):
    """Entries touching the given criterion texts, plus the most recent ones not adopted."""
    hit = [e for e in entries if {text_key(c) for c in e["before"] + e["after"]} & set(texts)]
    rejected = [e for e in entries if not e["selected"]][-last_rejected:]
    out = []
    for e in hit + rejected:
        if not any(e is x for x in out):
            out.append(e)
    return out


def _status(e):
    if e["selected"]:
        return "adopted"
    if e["delta"] is None:
        return "not scored"
    return "judged acceptable, not selected" if e["adoptable"] else "rejected"


def render(entries):
    lines = []
    for e in entries:
        s = f'- stage {e["stage"]}, iteration {e["iteration"]}: {e["operation"]} ({_status(e)}'
        s += f', judge change {e["delta"]:+.1f})' if e["delta"] is not None else ")"
        for c in e["before"]:
            s += f"\n  before: {crit_line(c)}"
        for c in e["after"]:
            s += f"\n  after:  {crit_line(c)}"
        s += f'\n  reason: {e["reason"]}'
        lines.append(s)
    return "\n".join(lines)


def reviews(entries, stage, qs, after_iteration):
    """Adopted modifications of `stage` whose new criteria are still in `qs` (kind-7 places)."""
    ids = {text_key(c): f"c{i}" for i, c in enumerate(criteria(qs), 1)}
    out = []
    for e in entries:
        if e["stage"] != stage or not e["selected"] or e["operation"] in ("remove", "reweight"):
            continue
        for c in e["after"]:
            cid = ids.get(text_key(c))
            if cid:
                out.append({"criterion": cid, "operation": e["operation"], "reason": e["reason"],
                            "expected_effect": e["expected_effect"], "after_iteration": after_iteration})
    return out
