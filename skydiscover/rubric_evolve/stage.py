"""One rubric-evolution stage: <= 3 iterations of proposer -> step 2 -> step 3 -> select."""
from __future__ import annotations

import copy
from dataclasses import dataclass

from skydiscover.rubric_evolve import judge as J
from skydiscover.rubric_evolve import places as P
from skydiscover.rubric_evolve import proposer as PR
from skydiscover.rubric_evolve import record as R
from skydiscover.rubric_evolve.calls import ask_checked
from skydiscover.rubric_evolve.qrubric import MAX_EVOLVED, apply, criteria, qkey, text_key, to_definition


@dataclass(frozen=True)
class StageConfig:
    max_iterations: int = 3
    answer_cap: int = 6
    call_attempts: int = 3


def _overlap(a, b):
    return bool(set(a["targets"]) & set(b["targets"]))


class StageEngine:
    def __init__(self, calls, task_text, refs, config: StageConfig = StageConfig()):
        self.calls, self.task_text, self.refs, self.cfg = calls, task_text, refs, config

    async def _ask(self, key, system, user, check):
        return await ask_checked(self.calls, key, system, user, check, self.cfg.call_attempts)

    async def run(self, stage, qs, answers, record, reviews=()):
        record = copy.deepcopy(record)
        weights = {f"c{i}": c["weight"] for i, c in enumerate(criteria(qs), 1)}
        places, ctx = P.find_places(answers, weights, reviews)
        base = {"stage": stage, "places": [p.kind for p in places], "iterations": [], "versions": [], "record": record}
        if not places:
            return base | {"status": "skipped_no_places", "selected": qs, "score": None}
        anchor, tried = await self._ask(f"evolve_anchor/{stage}", J.ANCHOR, J.anchor_user(self.task_text, qs, self.refs), J.parse_anchor)
        if anchor is None:
            return base | {"status": "judge_unavailable", "selected": qs, "score": None, "anchor_calls": tried}
        rt_text = {f"c{i}": text_key(c) for i, c in enumerate(criteria(qs), 1)}
        current, score, problems, shown = qs, anchor["overall"], anchor, set()
        for it in range(1, self.cfg.max_iterations + 1):
            # places computed at stage start, shown in the current numbering; places on modified criteria are dropped
            now = {text_key(c): f"c{i}" for i, c in enumerate(criteria(current), 1)}
            idmap = {c: now.get(t) for c, t in rt_text.items()}
            pending = [p for p in places if p.key not in shown and all(idmap.get(c) for c in p.criteria)]
            row = {"iteration": it, "start_score": score}
            answers_text = places_text = None
            chosen = []
            if pending:
                answers_text, places_text, chosen, row["materials"] = P.render_materials(
                    pending, ctx, self.cfg.answer_cap, idmap, note=P.L2_NOTE)
            shown |= {p.key for p in chosen}
            involved = {rt_text[c] for p in chosen for c in p.criteria}
            user = PR.user_message(self.task_text, current, problems["main_problems"], answers_text=answers_text,
                                   places_text=places_text, n_answers=len(answers),
                                   record_text=R.render(R.relevant(record, involved)))
            data, row["propose_calls"] = await self._ask(f"evolve_propose/{stage}/it{it}",
                                                         PR.SYSTEM, user,
                                                         lambda d: d if isinstance(d.get("modifications"), list) else None)
            mods, invalid = PR.valid_mods(data, current) if data else ([], [])
            row.update(proposed=len((data or {}).get("modifications") or []), invalid=[x["why"] for x in invalid])
            if not mods:
                row["stop"] = "no_modifications"
                base["iterations"].append(row)
                break
            # step 2: each modification alone
            alts = [apply(current, [m]) for m in mods]
            joint, row["joint_calls"] = await self._ask(f"evolve_joint/{stage}/it{it}", J.JOINT,
                                                        J.joint_user(self.task_text, current, problems, alts, self.refs),
                                                        lambda d: J.parse_scores(d, "M", len(alts), "effect"))
            joint = joint or {}
            singles = []
            for i, alt in enumerate(alts, 1):
                s = joint.get(f"M{i}")
                singles.append({"label": f"M{i}", "mods": [i - 1], "qs": alt, "score": s["overall"] if s else None,
                                "effect": s["effect"] if s else "", "combo": False})
            place_of = {f"P{i}": p for i, p in enumerate(chosen, 1)}
            entries = []
            for s in singles:
                m = mods[s["mods"][0]]
                delta = None if s["score"] is None else s["score"] - score
                entries.append(R.entry(stage, it, s["label"], m, current, place_of.get(str(m.get("source", "")).strip()),
                                       delta, s["effect"], delta is not None and delta >= 0))
            record += entries
            # adoptable: delta >= 0; among overlapping targets keep the higher delta (earlier on a tie)
            ok = sorted([s for s in singles if s["score"] is not None and s["score"] - score >= 0],
                        key=lambda s: (-s["score"], s["mods"][0]))
            adoptable = []
            for s in ok:
                if not any(_overlap(mods[s["mods"][0]], mods[a["mods"][0]]) for a in adoptable):
                    adoptable.append(s)
            adoptable.sort(key=lambda s: s["mods"][0])
            row["adoptable"] = [s["label"] for s in adoptable]
            # step 3: all adoptable together, and all-but-one of each
            combos = []
            if adoptable:
                idx = [s["mods"][0] for s in adoptable]
                sets = [idx] + ([[j for j in idx if j != i] for i in idx] if len(idx) >= 2 else [])
                seen = set()
                for chosen_set in sets:
                    q = apply(current, [mods[j] for j in chosen_set])
                    if qkey(q) in seen:
                        continue
                    seen.add(qkey(q))
                    if len(criteria(q)) > max(MAX_EVOLVED, len(criteria(current))):
                        row.setdefault("over_limit_combos", []).append([f"M{j + 1}" for j in chosen_set])
                        continue
                    try:
                        to_definition(q)   # modifications valid alone can clash together (e.g. a repeated assertion)
                    except ValueError:
                        row.setdefault("invalid_combos", []).append([f"M{j + 1}" for j in chosen_set])
                        continue
                    combos.append({"mods": chosen_set, "qs": q, "combo": True})
            if combos:                     # every combination can be skipped (size limit, repeated assertion)
                got, row["combo_calls"] = await self._ask(f"evolve_combo/{stage}/it{it}", J.COMBO,
                                                          J.combo_user(self.task_text, current, problems, [c["qs"] for c in combos], self.refs),
                                                          lambda d: J.parse_scores(d, "K", len(combos), "main_problems"))
                for i, c in enumerate(combos, 1):
                    s = (got or {}).get(f"K{i}")
                    c.update(label=f"K{i}", score=s["overall"] if s else None, judge=s)
            # select: highest score, then more modifications, then combo, then earlier
            cands = [c for c in singles + combos if c["score"] is not None]
            pos = {id(c): n for n, c in enumerate(cands)}
            best = max(cands, key=lambda c: (c["score"], len(c["mods"]), c["combo"], -pos[id(c)]), default=None)
            if best is None or best["score"] <= score:
                row["stop"] = "no_better"
                base["iterations"].append(row)
                break
            row["selected"] = best["label"]
            for e in entries:
                e["selected"] = int(e["label"][1:]) - 1 in best["mods"]
            # next baseline and main problems: the step-3 twin if scored, otherwise one more anchor call
            twin = next((c for c in combos if c["score"] is not None and qkey(c["qs"]) == qkey(best["qs"])), None)
            current = best["qs"]
            if twin is not None:
                score, problems = twin["score"], twin["judge"]
            else:
                re_anchor, row["reanchor_calls"] = await self._ask(f"evolve_reanchor/{stage}/it{it}", J.ANCHOR,
                                                                   J.anchor_user(self.task_text, current, self.refs), J.parse_anchor)
                if re_anchor is not None:
                    score, problems = re_anchor["overall"], re_anchor
                else:
                    score, problems = best["score"], {**problems, "overall": best["score"]}
            row["end_score"] = score
            base["iterations"].append(row)
            base["versions"].append(current)
        return base | {"status": "complete", "selected": current, "score": score, "record": record}
