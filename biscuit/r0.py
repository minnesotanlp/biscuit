"""Inputs prepared before the search: web background, the initial rubric R0 (write, then audit), and a first answer."""

from skydiscover.rubric_evolve import qrubric as Q
from skydiscover.rubric_evolve import references as RF
from skydiscover.rubric_evolve.calls import ask_checked
from skydiscover.rubric_evolve.prompts import load

WRITE, AUDIT = load("r0_write_system"), load("r0_audit_system")


async def retrieve_background(task, calls, tavily_key, raw_path):
    """Three search queries written from the task text, Tavily search, and up to three documents' matching passages."""
    bg = await RF.retrieve_background(task.id, task.text, calls, tavily_key, raw_path)
    return [{k: x[k] for k in ("url", "title", "text")} for x in bg["kept"]], bg["queries"]


async def write_r0(task, calls):
    """R0 from the task and its references: a first call drafts the questions and criteria, a second audits the draft.
    Returns (questions with criteria, log). If the audit fails, the draft is kept."""
    user = RF.r0_refs(task.references) + "=== Task ===\n" + task.text
    draft, w = await ask_checked(calls, f"r0_write/{task.id}", WRITE, user, Q.write_parse)
    if draft is None:
        raise RuntimeError(f"R0 draft failed for {task.id}: {w}")
    au, a = await ask_checked(calls, f"r0_audit/{task.id}", AUDIT, user + "\n\n=== Draft rubric ===\n" + Q.render_draft(draft["questions"]),
                              Q.audit_parse)
    final, log = Q.apply_audit(draft["questions"], au or {})
    return final, {"draft": draft["questions"], "audit": au, "audit_log": log, "calls": w + a}


async def zero_shot_answer(task, pool):
    """A first answer from one call to the generator model with the task conversation as is."""
    r = await pool.generate(None, [{"role": m["role"], "content": m["content"]} for m in task.messages])
    if getattr(r, "finish_reason", "stop") != "stop" or not (r.text or "").strip():
        raise RuntimeError(f"No complete first answer for {task.id}")
    return r.text
