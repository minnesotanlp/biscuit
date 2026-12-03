"""Question-grouped rubric.

A rubric is a list of questions; each holds atomic criteria {"name", "assertion", "weight"} with an integer weight
in -10..10, not 0 (R0 criteria may also carry "basis"). The answer scorer reads a RubricDefinition derived from it:
binary assessment, the assertion as predicate, expected = weight > 0, scorer weight = |w| in 1..10.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from skydiscover.evaluation import RubricDefinition

NEED = {"add": (0, 1), "rewrite": (1, 1), "reweight": (1, 1), "remove": (1, 0), "split": (1, 2), "merge": (2, 1)}
MAX_CRITERIA = 20
# Size limit during evolution keeps the rubric bounded. Growth beyond it is rejected; rewrite, reweight, merge and
# remove stay allowed.
MAX_EVOLVED = 30


def ok_crit(c: Any) -> bool:
    return (isinstance(c, dict) and all(isinstance(c.get(k), str) and c[k].strip() for k in ("name", "assertion"))
            and type(c.get("weight")) is int and -10 <= c["weight"] <= 10 and c["weight"] != 0)


def criteria(qs: List[dict]) -> List[dict]:
    return [c for q in qs for c in q["criteria"]]


def normalize(qs: List[dict]) -> List[dict]:
    out = []
    for q in qs:
        crit = []
        for c in q["criteria"]:
            item = {"name": c["name"].strip(), "assertion": c["assertion"].strip(), "weight": c["weight"]}
            if c.get("basis"):
                item["basis"] = c["basis"]
            crit.append(item)
        if crit:
            out.append({"question": q["question"].strip(), "criteria": crit})
    return out


def qkey(qs: List[dict]) -> str:
    return hashlib.sha256(json.dumps(normalize(qs), sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def text_key(c: dict) -> str:
    return " ".join(c["assertion"].split()).casefold()


def crit_line(c: dict) -> str:
    return f'[weight {abs(c["weight"])}] {c["name"]}: {c["assertion"]}' + (" (penalty if true)" if c["weight"] < 0 else "")


def render_ids(qs: List[dict]) -> str:
    """Proposer view: questions with criterion ids c1..cn (the scorer's ids)."""
    out, n = [], 0
    for i, q in enumerate(qs, 1):
        out.append(f'q{i}. {q["question"]}')
        for c in q["criteria"]:
            n += 1
            out.append(f'  c{n} [weight {c["weight"]}] {c["name"]}: {c["assertion"]}')
    return "\n".join(out)


def render_flat(qs: List[dict]) -> str:
    """Judge view: numbered criteria, penalties marked."""
    return "\n".join(f"{i}. {crit_line(c)}" for i, c in enumerate(criteria(qs), 1))


def render_draft(qs: List[dict]) -> str:
    """R0 audit view."""
    out = []
    for i, q in enumerate(qs, 1):
        out.append(f'q{i}. {q["question"]}')
        out += [f'  q{i}.{j} [weight {c["weight"]}; basis {c.get("basis", "?")}] {c["name"]}: {c["assertion"]}'
                for j, c in enumerate(q["criteria"], 1)]
    return "\n".join(out)


def describe(base: List[dict], new: List[dict]) -> str:
    a = [crit_line(c) for c in criteria(base)]
    b = [crit_line(c) for c in criteria(new)]
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if op == "insert":
            out += [f"Added criterion {j + 1}: {b[j]}" for j in range(j1, j2)]
        elif op == "delete":
            out += [f"Removed criterion (was {i + 1} in the current rubric): {a[i]}" for i in range(i1, i2)]
        else:
            for k in range(max(i2 - i1, j2 - j1)):
                i, j = i1 + k, j1 + k
                if i < i2 and j < j2:
                    out.append(f"Changed criterion {i + 1} (now {j + 1})\n  from: {a[i]}\n  to:   {b[j]}")
                elif i < i2:
                    out.append(f"Removed criterion (was {i + 1} in the current rubric): {a[i]}")
                else:
                    out.append(f"Added criterion {j + 1}: {b[j]}")
    return "\n".join(out)


def question_key(text: str) -> str:
    """Question identity: case, spacing and surrounding punctuation or quotes do not make a different question."""
    return " ".join(text.split()).casefold().strip(" .?!:;,。？！：；，、\"'“”‘’")


_QREF = re.compile(r"[qQ](\d+)(?:\s*[.:：、)]\s*(.*))?", re.S)


def qref(nc: dict, nq: int):
    """An existing question's index, "bad" for an unknown bare id, new question text, or None (keep the default).
    "q2. <text>" means q2; with an id beyond the rubric, the text after it is a new question."""
    ref = str(nc.get("question", "")).strip()
    m = _QREF.fullmatch(ref)
    if m:
        if 1 <= int(m.group(1)) <= nq:
            return int(m.group(1)) - 1
        return (m.group(2) or "").strip() or "bad"
    return ref or None


def merge_questions(qs: List[dict]) -> List[dict]:
    out, at = [], {}
    for q in qs:
        k = question_key(q["question"])
        if k in at:
            at[k]["criteria"] += q["criteria"]
        else:
            at[k] = {**q, "criteria": list(q["criteria"])}
            out.append(at[k])
    return out


def apply(qs: List[dict], mods: List[dict]) -> List[dict]:
    """Rewrite/reweight/split/merge stay in the first target's question unless a new criterion names another;
    add goes to the question it names (an existing id such as q2, or question text; text matching an existing
    question up to case, spacing and punctuation is that question)."""
    nq = len(qs)
    known = {}
    for i, q in enumerate(qs):
        known.setdefault(question_key(q["question"]), i)
    where = [(qi, c) for qi, q in enumerate(qs) for c in q["criteria"]]
    repl, adds, texts = {}, [], {}

    def place(nc, default):
        ref = qref(nc, nq)
        if ref is None or isinstance(ref, int):
            return default if ref is None else ref
        k = question_key(ref)
        if k in known:
            return known[k]
        return texts.setdefault(k, ref)

    for m in mods:
        tg = [int(x[1:]) - 1 for x in m["targets"]]
        put = lambda nc, d: (place(nc, d), {k: nc[k] for k in ("name", "assertion", "weight")})
        if m["operation"] == "add":
            adds += [put(nc, None) for nc in m["new_criteria"]]
        else:
            repl[tg[0]] = [put(nc, where[tg[0]][0]) for nc in m["new_criteria"]]
            for x in tg[1:]:
                repl[x] = []
    seq = []
    for i, w in enumerate(where):
        seq += repl.get(i, [w])
    seq += adds
    groups, order = {}, list(range(nq))
    for key, c in seq:
        if isinstance(key, str) and key not in order:
            order.append(key)
        groups.setdefault(key, []).append(c)
    return [{"question": qs[k]["question"] if isinstance(k, int) else k, "criteria": groups[k]} for k in order if groups.get(k)]


def check_mod(m: dict, n: int, nq: int) -> Optional[str]:
    op, tg, nc = m.get("operation"), m.get("targets") or [], m.get("new_criteria") or []
    if not isinstance(op, str) or op not in NEED:
        return "operation"
    if not isinstance(tg, list):
        return "targets"
    if not isinstance(nc, list) or len(tg) != NEED[op][0] or len(nc) != NEED[op][1]:
        return "counts"
    if not all(isinstance(x, str) and re.fullmatch(r"c\d+", x) and 1 <= int(x[1:]) <= n for x in tg) or len(set(tg)) != len(tg):
        return "targets"
    if not all(isinstance(c, dict) and ok_crit(c) for c in nc):
        return "criterion format"
    if any(qref(c, nq) == "bad" for c in nc) or (op == "add" and qref(nc[0], nq) is None):
        return "question"
    return None


def to_definition(qs: List[dict]) -> Tuple[RubricDefinition, List[int]]:
    crit, qmap, seen = [], [], set()
    for qi, q in enumerate(qs):
        for c in q["criteria"]:
            name = c["name"].strip()
            if name.lower() in seen:
                name = f"{name} ({len(crit) + 1})"
            seen.add(name.lower())
            crit.append({"name": name, "description": c["assertion"].strip(), "weight": abs(c["weight"]),
                         "assessment": {"type": "binary", "predicate": c["assertion"].strip(), "expected": c["weight"] > 0}})
            qmap.append(qi)
    return RubricDefinition.from_mapping({"criteria": crit}), qmap


def view(qs: List[dict]) -> Dict[str, Any]:
    d, qmap = to_definition(qs)
    return {"definition": d, "questions": [q["question"] for q in qs], "qmap": qmap}


def _reject_constant(name):
    raise ValueError(f"Non-finite JSON number: {name}")


def parse_object(text: str) -> Optional[dict]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        # NaN/Infinity would later break the store's allow_nan=False freeze on every replay.
        value = json.loads(m.group(0), parse_constant=_reject_constant)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def write_parse(data: dict) -> Optional[dict]:
    if not isinstance(data.get("questions"), list) or not data["questions"]:
        return None
    for q in data["questions"]:
        if not isinstance(q, dict) or not isinstance(q.get("question"), str) or not isinstance(q.get("criteria"), list) \
                or not q["criteria"] or not all(ok_crit(c) for c in q["criteria"]):
            return None
    if len({text_key(c) for c in criteria(data["questions"])}) != len(criteria(data["questions"])):
        return None                       # a repeated assertion cannot be scored; the write call is retried
    return data


def audit_parse(data: dict) -> Optional[dict]:
    return data if all(isinstance(data.get(k, []), list) for k in ("add", "fix", "fix_questions")) else None


def apply_audit(qs: List[dict], au: dict, max_criteria: int = MAX_CRITERIA):
    """Audit edits that are malformed or would repeat an existing assertion are dropped (logged), never raised. Additions
    stop at max_criteria (a caller may pass a larger limit for a richer R0)."""
    qs = [{"question": q["question"], "criteria": [dict(c) for c in q["criteria"]]} for q in qs]
    log = {"fixed": [], "added": [], "questions_fixed": [], "dropped": []}
    texts = lambda: [text_key(c) for c in criteria(qs)]
    for f in au.get("fix", []):
        m = re.fullmatch(r"q(\d+)\.(\d+)", str(f.get("id", ""))) if isinstance(f, dict) else None
        c = {k: f.get(k) for k in ("name", "assertion", "weight")} if m else {}
        if m and ok_crit(c) and 1 <= int(m.group(1)) <= len(qs) and 1 <= int(m.group(2)) <= len(qs[int(m.group(1)) - 1]["criteria"]):
            group = qs[int(m.group(1)) - 1]["criteria"]
            old = group[int(m.group(2)) - 1]
            others = texts()
            others.remove(text_key(old))
            if text_key(c) not in others:
                group[int(m.group(2)) - 1] = c
                log["fixed"].append(f)
                continue
        log["dropped"].append(f)
    for f in au.get("fix_questions", []):
        m = re.fullmatch(r"q(\d+)", str(f.get("id", ""))) if isinstance(f, dict) else None
        if m and 1 <= int(m.group(1)) <= len(qs) and isinstance(f.get("question"), str) and f["question"].strip():
            qs[int(m.group(1)) - 1]["question"] = f["question"]
            log["questions_fixed"].append(f)
        else:
            log["dropped"].append(f)
    for a in au.get("add", []):
        c = {k: a.get(k) for k in ("name", "assertion", "weight")} if isinstance(a, dict) else {}
        if not ok_crit(c) or text_key(c) in texts() or sum(len(q["criteria"]) for q in qs) >= max_criteria:
            log["dropped"].append(a)
            continue
        ref = qref(a, len(qs))
        if ref == "bad":
            ref = str(a.get("question", "")).strip()
        if isinstance(ref, int):
            q = qs[ref]
        else:
            ref = ref or "Other issues"
            q = next((q for q in qs if question_key(q["question"]) == question_key(ref)), None)
            if q is None:
                q = {"question": ref, "criteria": []}
                qs.append(q)
        q["criteria"].append(c)
        log["added"].append(a)
    return merge_questions(qs), log
