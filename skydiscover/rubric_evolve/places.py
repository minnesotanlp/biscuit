"""Places located by statistics over the answers scored with the current rubric (code, no model calls).

Every criterion is binary. Kind 7 reviews the previous stage's adopted modifications (a second use of the
modification record).
"""
from __future__ import annotations

import difflib
import json
import math
import re
import statistics as st
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from skydiscover.rubric_evolve.prompts import load

PASS = 0.999
L2_NOTE = load("l2_note")


@dataclass(frozen=True)
class ScoredAnswer:
    id: str
    text: str
    iteration: int
    parent: Optional[str]
    total: float
    scores: Dict[str, float]
    evidence: Dict[str, str]


@dataclass
class Place:
    kind: int
    order: Tuple
    answers: List[str]
    criteria: List[str]
    pairs: List[Tuple[str, str]]
    info: Dict[str, Any]

    @property
    def key(self) -> str:
        return json.dumps([self.kind, self.answers, self.criteria, [list(p) for p in self.pairs]])


toks = lambda s: re.findall(r"[一-鿿]|[A-Za-z0-9]+", s)


def change(a, b):
    """Share of tokens changed between two texts, and the number of changed tokens."""
    ta, tb = toks(a), toks(b)
    sm = difflib.SequenceMatcher(None, ta, tb, autojunk=False)
    n = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")
    return 1 - sm.ratio(), n


def units(s):
    return [u.strip() for u in re.split(r"\n+|(?<=[.!?。！？；])\s+", s) if u.strip()]


def diff_text(a, b, limit=3000):
    ua, ub = units(a), units(b)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ua, ub, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if i2 > i1:
            out.append("  PARENT: " + " ".join(ua[i1:i2]))
        if j2 > j1:
            out.append("  CHILD:  " + " ".join(ub[j1:j2]))
    s = "\n".join(out)
    return s if len(s) <= limit else s[:limit] + " ...[diff truncated]"


def clip(s, n=700):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n] + " ..."


def top_tied(answers: List[ScoredAnswer]) -> List[str]:
    """Kind-1 rule: up to 3 distinct answers within 0.02 of the best total."""
    if not answers:
        return []
    pop = {a.id: a for a in answers}
    rank = sorted(pop, key=lambda k: (-pop[k].total, -pop[k].iteration))
    best = pop[rank[0]].total
    keep = []
    for k in [k for k in rank if pop[k].total >= best - 0.02]:
        if all(change(pop[k].text, pop[j].text)[0] > 0.10 for j in keep):
            keep.append(k)
        if len(keep) == 3:
            break
    return keep


def find_places(answers: List[ScoredAnswer], weights: Dict[str, int], reviews=()):
    if not answers:
        return [], None
    pop = {a.id: a for a in answers}
    ids = list(pop)
    crit = sorted(weights, key=lambda c: int(c[1:]))
    W = {c: abs(weights[c]) for c in crit}
    T = {k: pop[k].total for k in ids}
    S = {k: pop[k].scores for k in ids}
    E = {k: pop[k].evidence for k in ids}
    it = {k: pop[k].iteration for k in ids}
    rank = sorted(ids, key=lambda k: (-T[k], -it[k]))
    best = rank[0]
    P: List[Place] = []

    # 1. top answers cannot be separated
    keep = top_tied(answers)
    if len(keep) >= 2:
        P.append(Place(1, (0, 0), keep, [], [], {"n_tied": sum(T[k] >= T[best] - 0.02 for k in ids)}))

    n = len(ids)
    low = sorted(ids, key=lambda k: (T[k], it[k]))[:math.ceil(n / 4)]
    pairs = [(pop[k].parent, k) for k in ids if pop[k].parent in S]
    ch = {(p, k): change(pop[p].text, pop[k].text) for p, k in pairs}
    for c in crit:
        rate = sum(S[k][c] >= PASS for k in ids) / n
        # 2. everyone passes
        if rate >= 0.9 and all(S[k][c] >= PASS for k in low):
            weak = min((k for k in ids if S[k][c] >= PASS), key=lambda k: (T[k], it[k]))
            P.append(Place(2, (1, -W[c]), [weak, best] if weak != best else [weak], [c], [], {"rate": rate}))
        # 3. nobody passes although the generator was told
        told = sum(1 for p, k in pairs if S[p][c] < PASS)
        if rate <= 0.1 and told >= 5:
            close = max(ids, key=lambda k: (S[k][c], T[k]))
            conf = [(p, k) for p, k in pairs if S[k][c] - S[p][c] > 0.1 and any(S[k][d] < S[p][d] - 0.1 for d in crit if d != c)]
            P.append(Place(3, (1, -W[c]), [close], [c], conf[:2], {"rate": rate, "told": told, "n_conflict": len(conf)}))
    # 4. big change, no criterion moved
    for p, k in sorted(pairs, key=lambda x: -ch[x][0]):
        if ch[(p, k)][0] >= 0.30 and all(S[p][c] == S[k][c] for c in crit):
            P.append(Place(4, (2, -ch[(p, k)][0]), [p, k] if ch[(p, k)][0] > 0.6 else [], [], [(p, k)], {"change": ch[(p, k)][0]}))
    # 5. large gain
    gain5 = set()
    for p, k in pairs:
        g = T[k] - T[p]
        if g >= 0.10:
            gain5.add((p, k))
            rising = [c for c in crit if S[k][c] - S[p][c] > 0.1]
            P.append(Place(5, (3, -g / max(ch[(p, k)][1], 1)), [], rising, [(p, k)], {"gain": g, "changed_tokens": ch[(p, k)][1]}))
    # 7. review of the previous stage's adopted modifications (after kind 5, before kind 6)
    for r in reviews:
        c = r["criterion"]
        if c not in W:
            continue
        since = [k for k in ids if it[k] > r["after_iteration"]]
        if since:
            P.append(Place(7, (3, 1, -W[c]), [best], [c], [], {"n": len(since), "passed": sum(S[k][c] >= PASS for k in since),
                                                                 **{x: r[x] for x in ("operation", "reason", "expected_effect")}}))
    # 6. judgment flips with a small change
    for c in crit:
        fl = [(p, k) for p, k in pairs if (p, k) not in gain5 and ch[(p, k)][0] <= 0.10 and S[p][c] != S[k][c]]
        if len(fl) >= 2:
            P.append(Place(6, (4, -W[c]), [], [c], fl[:2], {"n_flips": len(fl)}))
    P.sort(key=lambda x: x.order)
    return P, {"pop": pop, "T": T, "S": S, "E": E, "it": it, "best": best, "ids": ids, "crit": crit}


PAST = {"add": "added", "rewrite": "rewritten", "split": "split", "merge": "merged"}


def render_materials(places: List[Place], ctx, cap: int, idmap: Dict[str, Optional[str]], note: str = L2_NOTE):
    """Pick places in priority order while the text fits about `cap` answers; criterion ids shown in current numbering
    (`idmap` maps a stage-start id to its current id, or None when that criterion was modified)."""
    pop, T, S, E, it = ctx["pop"], ctx["T"], ctx["S"], ctx["E"], ctx["it"]
    cid = lambda c: idmap[c]
    med = st.median(len(pop[k].text) for k in ctx["ids"])
    budget = cap * med
    full, used, chosen, label = [ctx["best"]], len(pop[ctx["best"]].text), [], {}
    for p in places:
        if any(not idmap.get(c) for c in p.criteria):
            continue
        need = [k for k in p.answers if k not in full]
        snip = sum(min(3000, len(diff_text(pop[a].text, pop[b].text))) for a, b in p.pairs if a not in full or b not in full)
        cost = sum(len(pop[k].text) for k in need) + snip
        if used + cost <= budget:
            full += need
            used += cost
            chosen.append(p)
    for i, k in enumerate(full, 1):
        label[k] = f"A{i}"
    lab = lambda k: label.get(k) or f"answer from iteration {it[k]}"
    line = lambda k: " ".join(f"{cid(c)}={S[k][c]:.2f}" for c in ctx["crit"] if idmap.get(c))
    ans = [f'--- {label[k]} (iteration {it[k]}, total {T[k]:.3f}{", current best" if k == ctx["best"] else ""}) ---\n'
           f"Criterion scores: {line(k)}\n\n{pop[k].text}" for k in full]

    def pair_block(a, b, crits):
        s = f"{lab(a)} (total {T[a]:.3f}) -> child {lab(b)} (total {T[b]:.3f}); changed {change(pop[a].text, pop[b].text)[0]:.0%}\n"
        if a not in full or b not in full:
            s += "Changed passages:\n" + diff_text(pop[a].text, pop[b].text) + "\n"
        for d in crits:
            if idmap.get(d):
                s += f"  {cid(d)} before ({S[a][d]:.2f}): {clip(E[a][d])}\n  {cid(d)} after  ({S[b][d]:.2f}): {clip(E[b][d])}\n"
        return s

    pl = []
    for i, p in enumerate(chosen, 1):
        c = cid(p.criteria[0]) if p.criteria else None
        raw = p.criteria[0] if p.criteria else None
        if p.kind == 1:
            body = (f'Top answers cannot be separated: {", ".join(lab(k) for k in p.answers)} have total scores within 0.02 of the best '
                    f'({p.info["n_tied"]} answers are in that range) but differ in content. Decide whether their differences matter for this '
                    "task. If an important difference is not checked by any criterion, add a criterion; if an existing criterion gives "
                    "full credit to clearly different quality, make it require the specific content. If the differences are equally "
                    "good alternatives, change nothing.")
        elif p.kind == 2:
            w, b = p.answers[0], ctx["best"]
            body = (f'Criterion {c} is passed by {p.info["rate"]:.0%} of all {len(ctx["ids"])} answers, including every answer in the lowest-scoring '
                    f"quarter. Scorer evidence for {c} on the lowest-scoring answer that passes it, {lab(w)} (total {T[w]:.3f}): {clip(E[w][raw])}\n"
                    f"On the current best answer {lab(b)}: {clip(E[b][raw])}\n"
                    f"Decide whether {c} is a basic requirement every answer should meet (change nothing) or too broad, so that a "
                    "one-line mention earns the same credit as substantive content (state the specific content required).")
        elif p.kind == 3:
            k = p.answers[0]
            body = (f'Criterion {c} is passed by only {p.info["rate"]:.0%} of answers, although {p.info["told"]} children were generated from parents '
                    f"that failed it {note}. Highest score on {c}: {lab(k)} ({S[k][raw]:.2f}); scorer evidence: {clip(E[k][raw])}\n")
            if p.pairs:
                body += f'{p.info["n_conflict"]} parent->child changes raised {c} while another criterion fell, for example:\n' + "".join(
                    pair_block(a, b2, [raw] + [d for d in ctx["crit"] if d != raw and S[b2][d] < S[a][d] - 0.1]) for a, b2 in p.pairs)
            body += (f"Decide whether {c} is correct but hard (change nothing), unclear so that answers that do it are judged as failing "
                     "(make it checkable), or wrong for this task (it conflicts with the task or another criterion, asks for information "
                     "the task does not give, or is over-narrow). Failing answers alone are not a reason to weaken it.")
        elif p.kind == 4:
            a, b2 = p.pairs[0]
            body = (f'A child changed {p.info["change"]:.0%} of its parent\'s text, but no criterion score changed.\n' + pair_block(a, b2, []) +
                    "Decide whether this change matters for this task and whether it made the answer better or worse. If it matters and "
                    "no criterion checks it, add a criterion (or a penalty criterion); if a criterion is too broad to see it, make it "
                    "specific. If it does not matter (rewording, formatting, length), change nothing.")
        elif p.kind == 5:
            a, b2 = p.pairs[0]
            names = ", ".join(cid(d) for d in p.criteria if idmap.get(d))
            body = (f'A child scored {p.info["gain"]:+.3f} higher than its parent after changing {p.info["changed_tokens"]} words; the gain came from '
                    f'{names or "small changes on several criteria"}.\n' + pair_block(a, b2, p.criteria) +
                    "Decide whether the added content really achieves what each of these criteria intends. If it passes only by wording "
                    "(a keyword, a restatement of the criterion, an unsupported claim), make the criterion require the specific content. "
                    "If the gain is real, change nothing.")
        elif p.kind == 7:
            b = ctx["best"]
            body = (f'In the previous rubric-evolution stage, criterion {c} was {PAST.get(p.info["operation"], p.info["operation"])} '
                    f'(reason given: {clip(p.info["reason"], 400)}). Expected effect: {clip(p.info["expected_effect"], 400)}\n'
                    f'On the {p.info["n"]} answers generated since, {c} was passed by {p.info["passed"]}. Scorer evidence on the current '
                    f"best answer {lab(b)}: {clip(E[b][raw])}\n"
                    "Decide whether the change had the intended effect. If it did not, revise the criterion (or revert it, with a "
                    "task-grounded reason); if it did, change nothing.")
        else:
            body = (f'Criterion {c} changed its judgment in {p.info["n_flips"]} parent->child pairs where the answer changed by at most 10%. '
                    "Examples:\n" + "".join(pair_block(a, b2, [raw]) for a, b2 in p.pairs) +
                    "If the criterion's wording is ambiguous, rewrite it so it can be checked against the answer text. If no ambiguity "
                    "is visible (the flips may be scorer noise), change nothing.")
        pl.append(f"--- P{i} ---\n{body}")
    stats = {"found": [p.kind for p in places], "chosen": [p.kind for p in chosen], "answers": len(full),
             "chars": round(used), "budget": round(budget)}
    return "\n\n".join(ans), ("\n\n".join(pl) if pl else None), chosen, stats
