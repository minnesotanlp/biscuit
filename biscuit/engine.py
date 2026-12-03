"""The BISCUIT loop: OpenEvolve answer search, with rubric-evolution stages at fixed generations.

Every `every` generations (none in the last `tail`), a stage proposes, judges and combines rubric modifications from
the answers scored under the current rubric; the adopted rubric replaces the old one and the population is rescored,
keeping judgments on criteria whose text is unchanged. After the last generation the whole history is ranked with the
final rubric. Every model call is stored, so an interrupted run resumes without sending a request again.
"""
from __future__ import annotations

import asyncio
import copy
import dataclasses
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import yaml

from biscuit.task import TextAnswerCheck
from skydiscover.evaluation.rubric import RubricDefinition, RubricEvaluator, _hash
from skydiscover.llm.llm_pool import LLMPool
from skydiscover.rubric_evolve import places as P
from skydiscover.rubric_evolve import qrubric as Q
from skydiscover.rubric_evolve import record as R
from skydiscover.rubric_evolve.calls import evolve_model, text_calls
from skydiscover.rubric_evolve.stage import StageConfig, StageEngine
from skydiscover.runner import Runner
from skydiscover.rubric_evolve.store import BudgetExhausted, Candidate, ProviderQuotaExhausted, StudyStore

PROTOCOL = "biscuit-1"
FEEDBACK = re.compile(r"^(c\d+)\. .*?\nScore: [\d.]+\nEvidence: (.*?)(?=\nc\d+\. |\Z)", re.M | re.S)


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


@dataclasses.dataclass(frozen=True)
class Plan:
    generations: int = 70      # answer generations after the initial answer
    every: int = 12            # a rubric stage after every `every` generations
    tail: int = 10             # no stage in the last `tail` generations

    def triggers(self):
        return tuple(range(self.every, self.generations - self.tail + 1, self.every))


class BiscuitRunner(Runner):
    """Keep a produced answer pending if its measurement is unavailable."""

    def _save_checkpoint(self, iteration):
        # The checksummed progress and journal already hold every attempt, score and RNG state.
        self._save_progress()

    def _on_step(self, event):
        if event.get("event") == "iteration_ready":
            records = event["result"].get("attempt_records", [])
            last = records[-1] if records else {}
            if last.get("solution") and last.get("status") in {"scoring_error", "failed", "generated"}:
                for record in records:
                    self._remember_attempt(record)
                if self.pending_iteration:
                    self.pending_iteration["record"] = copy.deepcopy(last)
                    self.pending_iteration["scoring_paused"] = True
                self._save_progress()
                raise RuntimeError("Answer preserved; internal scoring unavailable")
            if self.pending_iteration and self.pending_iteration.get("scoring_paused"):
                self.discovery_controller.shutdown_event.clear()
        super()._on_step(event)


def original_candidates(runner):
    """Every attempt in generation order, including answers evicted from the population and failed generations."""
    result = []
    for ordinal, (key, record) in enumerate(runner.attempt_records.items()):
        if not record.get("counts_as_generation") and record.get("kind") != "supplied_seed":
            continue
        parent = record.get("parent_origin_id", record.get("parent_id"))
        if parent in runner.database.programs:
            parent = runner.database.programs[parent].metadata.get("source_candidate_id", parent)
        artifacts = record.get("artifacts") or {}
        metrics = record.get("metrics") or {}
        metadata = record.get("evaluation_audit") or record.get("metadata") or record.get("rubric_metadata") or {}
        result.append(Candidate(
            id=record.get("candidate_id") or "attempt:" + str(key),
            solution=record.get("solution") or "",
            evidence=copy.deepcopy(artifacts.get("diagnostic_evidence", {})),
            parent_id=parent,
            solution_score=metrics.get("combined_score"),
            feedback=artifacts.get("feedback", ""),
            status=record.get("status", "failed"),
            generation_record={"attempt_key": key, "iteration": record.get("iteration", ordinal),
                               "attempt_number": record.get("attempt_number", 0), "response": record.get("llm_response"),
                               "changes": record.get("changes")},
            rubric_id=record.get("rubric_id") or metadata.get("rubric_id"),
            metrics=copy.deepcopy(metrics),
            criterion_records=copy.deepcopy(metadata.get("rubric_scoring", {}).get("criteria", {})),
        ))
    result.sort(key=lambda c: (c.generation_record["iteration"], c.generation_record["attempt_number"], c.id))
    return result


async def deploy_rubric(runner, target, *, measurement_epoch, semaphore=None, source_cache=None, source_epoch=None):
    """Replace the search's rubric and rescore the population. Each answer first keeps its judgments on criteria whose
    text the new rubric leaves unchanged, so only new or rewritten criteria are judged again. A retry after a failed
    deployment also reuses the scores that returned in the attempt before."""
    current = runner.discovery_controller.rubric_evaluator
    if target.identifier == current.definition.identifier:
        return {"status": "unchanged", "rubric_id": target.identifier,
                "epoch": current.measurement_epoch, "reused_measurements": 0}
    reused_count = carried_count = 0
    scorer = RubricEvaluator(target, current.llm_pool, task_statement=current.task_statement, config=current.config,
                             cache=current.cache, progress=current.progress, measurement_epoch=measurement_epoch)
    if source_cache is not None and source_epoch is not None:
        for program in runner.database.programs.values():
            if "diagnostic_evidence" not in program.artifacts:
                continue  # The transactional replacement validates population provenance.
            for repeat in range(current.config.score_repeats):
                reused = scorer.reuse_completed_score(program.solution, evidence=program.artifacts["diagnostic_evidence"],
                                                      source_cache=source_cache, source_epoch=source_epoch, replicate=repeat)
                reused_count += reused is not None
    for program in runner.database.programs.values():
        if "diagnostic_evidence" not in program.artifacts:
            continue
        prior = current.cache.get(program.metadata.get("rubric_score_cache_key"))
        carried_count += scorer.carry_over_unchanged(program.solution, evidence=program.artifacts["diagnostic_evidence"],
                                                     prior_definition=current.definition, prior_result=prior) is not None
    result = await runner.replace_rubric(target, measurement_epoch=measurement_epoch, semaphore=semaphore)
    return {**result, "epoch": measurement_epoch, "reused_measurements": reused_count,
            "carried_measurements": carried_count}


def scored_answers(runner):
    """Answers with scores under the current rubric: the rescored population plus history scored under it."""
    cur = runner.discovery_controller.rubric_evaluator.definition
    rid, keys = cur.identifier, list(cur.by_id)
    pop = {_hash(p.solution): (p.metrics, p.artifacts.get("feedback", "")) for p in runner.database.programs.values()
           if p.metadata.get("rubric_id") == rid}
    out = {}
    for c in original_candidates(runner):
        if c.status != "ok" or not c.solution:
            continue
        h = _hash(c.solution)
        if h in pop:
            metrics, fb = pop[h]
        elif c.rubric_id == rid:
            metrics, fb = c.metrics, c.feedback
        else:
            continue
        ev = dict(FEEDBACK.findall(fb or ""))
        out[c.id] = P.ScoredAnswer(id=c.id, text=c.solution, iteration=c.generation_record["iteration"], parent=c.parent_id,
                                   total=float(metrics["combined_score"]),
                                   scores={k: float(metrics[f"rubric_{k}"]) for k in keys},
                                   evidence={k: ev.get(k, "") for k in keys})
    return [a if a.parent in out else dataclasses.replace(a, parent=None) for a in out.values()]


def carry_over_history(scorer, items, known):
    """For each (answer, evidence), keep the judgments of its latest measurement among the `known` (rubric, epoch) pairs,
    newest first, on criteria whose text the scorer's rubric leaves unchanged. Returns how many answers were seeded."""
    n = 0
    for text, evidence in items:
        for definition, epoch in known:
            probe = RubricEvaluator(definition, scorer.llm_pool, task_statement=scorer.task_statement, config=scorer.config,
                                    measurement_epoch=epoch)
            prior = scorer.cache.get(probe.measurement_key(text, evidence))
            if prior is not None and prior.status == "ok":
                n += scorer.carry_over_unchanged(text, evidence=evidence, prior_definition=definition,
                                                 prior_result=prior) is not None
                break
    return n


def measured_versions(runner, store, stages, initial):
    """(rubric, measurement epoch) pairs the answers were scored under, newest first."""
    versions = runner.discovery_controller.rubric_versions
    out = []
    for n in sorted(stages, reverse=True):
        dep = (store.read(f"stage/{n}") or {}).get("deployment") or {}
        if dep.get("status") == "committed":
            out.append((RubricDefinition.from_mapping(versions[dep["target_id"]]), dep["epoch"]))
    return out + [(initial, "initial")]


def top_distinct(ranked, k=10):
    """The first k distinct texts of a ranking."""
    out, seen = [], set()
    for r in ranked:
        if r["sha256"] not in seen and len(out) < k:
            seen.add(r["sha256"])
            out.append(r)
    return out


async def final_ranking(runner, semaphore, known=()):
    """Rank the whole history with the final rubric. Only answers without a final-rubric score are scored, judging only
    the criteria whose text changed since each answer's latest measurement. Ties go to the earlier answer."""
    scorer = runner.discovery_controller.rubric_evaluator
    fid = scorer.definition.identifier
    in_pop = {_hash(p.solution) for p in runner.database.programs.values()}
    pop_score = {_hash(p.solution): float(p.metrics["combined_score"]) for p in runner.database.programs.values()
                 if p.metadata.get("rubric_id") == fid}
    cands = [c for c in original_candidates(runner) if c.status == "ok" and c.solution]
    have = {c.solution for c in cands if c.rubric_id == fid}
    need = sorted({c.solution for c in cands if _hash(c.solution) not in pop_score and c.solution not in have})
    evidence = {c.solution: c.evidence for c in cands}
    carried = carry_over_history(scorer, [(t, evidence[t]) for t in need], known) if known else 0

    async def one(text):
        async with semaphore:
            r = await scorer.evaluate(text, evidence=evidence[text])
        return text, (float(r.metrics["combined_score"]) if r.status == "ok" else None)
    rescored = dict(await asyncio.gather(*(one(t) for t in need)))
    history = {c.solution: c.solution_score for c in cands if c.rubric_id == fid}
    rows = []
    for c in cands:
        h = _hash(c.solution)
        if h in pop_score:
            s, source = pop_score[h], "population"
        elif c.solution in history:
            s, source = history[c.solution], "history"
        else:
            s, source = rescored.get(c.solution), "rescored"
        rows.append({"candidate_id": c.id, "birth_iteration": c.generation_record["iteration"], "score": s, "source": source,
                     "was_culled": h not in in_pop, "sha256": sha_text(c.solution), "solution": c.solution})
    ranked = sorted([r for r in rows if r["score"] is not None], key=lambda r: (-r["score"], r["birth_iteration"]))
    return {"rubric_id": fid, "rescored": len(need), "carried_over": carried,
            "unscored": sum(r["score"] is None for r in rows), "ranked": ranked,
            "top1": ranked[0] if ranked else None, "top10": top_distinct(ranked),
            "population_top1": next((r for r in ranked if not r["was_culled"]), None)}


async def evolve(task, config, initial_rubric, initial_answer, out, *, keys, plan=Plan(), concurrency=256,
                 quota_gate=None, resume_provider_quota=False, identity_extra=None):
    """Run BISCUIT on `task` into directory `out`. `initial_rubric` is R0 as questions with criteria; `keys` are the API
    keys, kept out of every stored record. Returns the result summary written to out/result.json."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)
    qs0 = initial_rubric
    d0, _ = Q.to_definition(qs0)
    refs = task.references
    identity = {"protocol": PROTOCOL, "task": {"messages": task.messages}, "plan": dataclasses.asdict(plan),
                "r0_qkey": Q.qkey(qs0), "refs_sha256": sha_text(json.dumps(refs, sort_keys=True, ensure_ascii=False)),
                "initial_answer_sha256": sha_text(initial_answer), **(identity_extra or {})}
    store = StudyStore(out / "study", identity, None, keys, quota_gate=quota_gate,
                       resume_provider_quota=resume_provider_quota)
    store.runtime["task_id"] = task.id
    rubric_path = out / "r0.yaml"
    serialized = yaml.safe_dump(d0.to_dict(), allow_unicode=True, sort_keys=False)
    if rubric_path.exists() and rubric_path.read_text() != serialized:
        raise ValueError("R0 changed for this output directory")
    rubric_path.write_text(serialized)
    config = copy.deepcopy(config)
    config.rubric.path = str(rubric_path.resolve())
    config.max_iterations = plan.generations
    trig = plan.triggers()
    runner = None
    try:
        runner = BiscuitRunner("unused_official.py", config=copy.deepcopy(config), output_dir=str(out / "solution"),
                               initial_solution=initial_answer, diagnostic_evaluator=TextAnswerCheck(),
                               record_call=lambda ev: store.record_call({**ev, "job": "solution"}),
                               check_call_budget=store.check_call_budget)
        await runner.initialize(str(runner.progress_path) if runner.progress_path.exists() else None)
        state = store.read("state") or {"versions": [{"stage": "r0", "iteration": 0, "qs": qs0}], "record": [], "last_stage": None}

        def register():
            # The generator sees each rubric through its question view (question headings and per-question counts).
            cb = runner.discovery_controller.context_builder
            cb.require_question_view = True
            for v in state["versions"]:
                cb.question_views[Q.to_definition(v["qs"])[0].identifier] = Q.view(v["qs"])
        register()
        engine = StageEngine(text_calls(LLMPool([evolve_model(SimpleNamespace(config=config))]), store), task.text, refs,
                             StageConfig())
        while True:
            if runner.pending_iteration or runner.pending_seed:
                # A generation interrupted by a crash is counted already; finish it before a stage or the final ranking.
                before = runner.generation_attempts_used
                runner.phase = f"solution/{before}"
                await runner.run_attempts(0)
                if runner.generation_attempts_used != before or runner.pending_iteration or runner.pending_seed:
                    raise RuntimeError("Interrupted generation could not be completed")
            n = runner.generation_attempts_used
            if n in trig and store.read(f"stage/{n}") is None:
                key = f"stage/{n}"
                # The stage input and result are saved before deployment, so a resume replays the same stage.
                inp_stage = store.read(key + "/input")
                if inp_stage is None:
                    last = state["last_stage"]
                    current = state["versions"][-1]["qs"]
                    inp_stage = store.freeze(key + "/input", {
                        "qs": current, "answers": [dataclasses.asdict(a) for a in scored_answers(runner)],
                        "reviews": R.reviews(state["record"], last["key"], current, last["n"]) if last else [],
                        "record": state["record"], "rubric_id": runner.discovery_controller.rubric_evaluator.definition.identifier})
                result = store.read(key + "/result")
                if result is None:
                    answers = [P.ScoredAnswer(**a) for a in inp_stage["answers"]]
                    result = store.freeze(key + "/result", await engine.run(
                        f"s{n}", inp_stage["qs"], answers, inp_stage["record"], inp_stage["reviews"]))
                d, _ = Q.to_definition(result["selected"])
                if not any(v["stage"] == f"s{n}" for v in state["versions"]):
                    state["versions"] += [{"stage": f"s{n}", "iteration": i + 1, "qs": v} for i, v in enumerate(result["versions"])]
                state["record"] = result["record"]
                if result["status"] != "skipped_no_places":
                    state["last_stage"] = {"key": f"s{n}", "n": n}
                register()
                store.put("state", state)
                deployment = store.read(key + "/deployment")
                if deployment is None:
                    # Each retry after a failed deployment runs under a new, recorded measurement epoch.
                    epochs = (store.read(key + "/deploy_epochs") or {"epochs": []})["epochs"]
                    previous = epochs[-1] if epochs else None
                    epoch = key if previous is None else f"{key}#retry{len(epochs)}"
                    store.put(key + "/deploy_epochs", {"epochs": epochs + [epoch]})
                    deployment = store.freeze(key + "/deployment", await deploy_rubric(
                        runner, d, measurement_epoch=epoch, semaphore=sem,
                        source_cache=runner.discovery_controller.rubric_evaluator.cache if previous else None,
                        source_epoch=previous))
                store.freeze(key, {k: v for k, v in result.items() if k != "record"} | {"deployment": deployment,
                                                                                       "rubric_id": d.identifier})
                store.save()
            if n >= plan.generations:
                break
            update = runner.discovery_controller.rubric_update
            if update and update.get("status") in {"preparing", "failed"}:
                raise RuntimeError("Rubric replacement pending outside a stage boundary")
            runner.phase = f"solution/{n + 1}"
            await runner.run_attempts(1)
            store.quota_gate.check()
            if (runner.generation_attempts_used != n + 1 or runner.pending_iteration or runner.pending_seed
                    or runner.discovery_controller.shutdown_event.is_set()):
                raise RuntimeError("Solution segment incomplete")
        final = store.read("final")
        if final is None:
            final = store.freeze("final", await final_ranking(runner, sem, measured_versions(runner, store, trig, d0)))
        result = {"status": "complete", "task_id": task.id, "final_rubric_id": final["rubric_id"],
                  "rubric_versions": state["versions"], "top1": final["top1"], "top10": final["top10"],
                  "model_calls": store.calls_used}
        write_outputs(out, state, final)
        write_json(out / "result.json", {k: v for k, v in result.items() if k not in ("top10",)})
        return result
    except (Exception, BudgetExhausted, ProviderQuotaExhausted) as exc:
        result = {"status": "incomplete", "task_id": task.id, "reason": type(exc).__name__, "message": str(exc)[:1000],
                  "generations_done": runner.generation_attempts_used if runner else 0}
        write_json(out / "result.json", result)
        return result
    finally:
        if runner:
            await asyncio.to_thread(runner.close)
        store.save()


def write_json(path, value):
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n")
    tmp.replace(path)


def write_outputs(out, state, final):
    """Readable outputs next to the stored run: the final rubric, every rubric version, the ranking and the Top-1."""
    out = Path(out)
    final_qs = next((v["qs"] for v in reversed(state["versions"]) if Q.to_definition(v["qs"])[0].identifier == final["rubric_id"]),
                    state["versions"][-1]["qs"])
    (out / "final_rubric.json").write_text(json.dumps(final_qs, ensure_ascii=False, indent=1) + "\n")
    (out / "rubric_versions.json").write_text(json.dumps(state["versions"], ensure_ascii=False, indent=1) + "\n")
    ranking = [{k: r[k] for k in ("candidate_id", "birth_iteration", "score", "sha256")} for r in final["ranked"]]
    (out / "ranking.json").write_text(json.dumps(ranking, indent=1) + "\n")
    top10 = [{k: r[k] for k in ("candidate_id", "birth_iteration", "score", "sha256", "solution")} for r in final["top10"]]
    (out / "top10.json").write_text(json.dumps(top10, ensure_ascii=False, indent=1) + "\n")
    if final["top1"]:
        (out / "top1.md").write_text(final["top1"]["solution"])
