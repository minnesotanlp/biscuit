"""Run BISCUIT on one task.

    python -m biscuit --task task.json --out runs/my_task                     # DeepSeek API (DEEPSEEK_API_KEY)
    python -m biscuit --task task.json --out runs/my_task --backbone gpt-oss-120b         # via OpenRouter
    python -m biscuit --task task.json --out runs/my_task --model qwen/qwen3.8-flash --provider alibaba
    python -m biscuit --task task.json --out runs/my_task --backbone gpt-oss-120b --prepare-backbone deepseek

Missing inputs are prepared first: web background (needs TAVILY_API_KEY), the initial rubric R0, and a zero-shot first
answer. The prepared task is saved as <out>/task.json. Rerunning the same command resumes an interrupted run.
"""
import argparse
import asyncio
import concurrent.futures
import copy
import fcntl
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from biscuit import r0 as R0
from biscuit.config import BACKBONES, build_config, openrouter_backbone
from biscuit.engine import Plan, evolve
from biscuit.task import Task
from skydiscover.llm.llm_pool import LLMPool, limit_model_requests
from skydiscover.rubric_evolve.calls import evolve_model, text_calls
from skydiscover.rubric_evolve.store import ProviderQuotaGate, StudyStore


def parse(argv):
    p = argparse.ArgumentParser(prog="python -m biscuit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", type=Path, required=True, help="task JSON file (see biscuit/task.py)")
    p.add_argument("--out", type=Path, required=True, help="output directory; rerun with the same one to resume")
    p.add_argument("--backbone", choices=tuple(BACKBONES), default="deepseek", help="model for every role")
    p.add_argument("--model", help="any OpenRouter model for every role instead of --backbone")
    p.add_argument("--provider", help="the one OpenRouter provider serving --model")
    p.add_argument("--omit-temperature", action="store_true", help="for an OpenRouter model that refuses a temperature")
    p.add_argument("--prepare-backbone", choices=tuple(BACKBONES),
                   help="model that prepares missing inputs (search queries, R0, first answer); default: the search model")
    p.add_argument("--generations", type=int, default=70, help="answer generations after the first answer")
    p.add_argument("--every", type=int, default=12, help="a rubric-evolution stage after every N generations")
    p.add_argument("--tail", type=int, default=10, help="no stage in the last N generations")
    p.add_argument("--seed", type=int, help="search seed (default 42)")
    p.add_argument("--concurrency", type=int, default=64, help="model requests in flight")
    p.add_argument("--resume-provider-quota", action="store_true",
                   help="after the provider reported an exhausted balance (HTTP 402), confirm it was topped up and resume")
    a = p.parse_args(argv)
    if bool(a.model) != bool(a.provider):
        p.error("--model and --provider go together")
    return a


def api_key(backbone):
    key = os.environ.get(backbone.key_env, "").strip()
    if not key:
        raise SystemExit(f"{backbone.key_env} is not set")
    return key


async def prepare(task, cfg, out, keys, backbone_name):
    """Fill in missing background, R0 and first answer; every model call is stored under <out>/prepare."""
    store = StudyStore(out / "prepare", {"protocol": "biscuit-prepare-1", "task": {"messages": task.messages},
                                         "references": task.references["examples"], "backbone": backbone_name},
                       None, keys)
    calls = text_calls(LLMPool([evolve_model(SimpleNamespace(config=cfg))]), store)
    try:
        if task.background is None:
            tavily = os.environ.get("TAVILY_API_KEY", "").strip()
            if not tavily:
                raise SystemExit("The task has no background and TAVILY_API_KEY is not set")
            task.background, task.queries = await R0.retrieve_background(task, calls, tavily, out / "prepare" / "search_raw.json")
        if task.rubric is None:
            task.rubric, log = await R0.write_r0(task, calls)
            (out / "r0_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1) + "\n")
        if task.initial_answer is None:
            path = out / "initial_answer.md"
            if path.exists():
                task.initial_answer = path.read_text()
            else:
                model = copy.deepcopy(cfg.llm.models[0])
                task.initial_answer = await R0.zero_shot_answer(task, LLMPool([model]))
                path.write_text(task.initial_answer)
    finally:
        store.save()
    task.save(out / "task.json")
    return task


def main(argv=None):
    a = parse(argv)
    if a.model:
        backbone = openrouter_backbone(a.model, a.provider, a.omit_temperature)
        name = a.model
    else:
        backbone, name = BACKBONES[a.backbone], a.backbone
    key = api_key(backbone)
    prep_name = a.prepare_backbone or name
    prep_backbone = BACKBONES[a.prepare_backbone] if a.prepare_backbone else backbone
    prep_key = api_key(prep_backbone)
    keys = tuple(dict.fromkeys(k for k in (key, prep_key, os.environ.get("TAVILY_API_KEY", "").strip()) if k))
    task = Task.load(a.task)
    a.out.mkdir(parents=True, exist_ok=True)
    lock = (a.out / "run.lock").open("a")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Another process is running in {a.out}") from None
    plan = Plan(a.generations, a.every, a.tail)
    cfg = build_config(task.messages, key, backbone=backbone, generations=plan.generations, seed=a.seed)
    prep_cfg = cfg if prep_backbone == backbone else build_config(task.messages, prep_key, backbone=prep_backbone)

    async def go():
        asyncio.get_running_loop().set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=128))
        with limit_model_requests(asyncio.Semaphore(a.concurrency)):
            t = await prepare(task, prep_cfg, a.out, keys, prep_name)
            return await evolve(t, cfg, t.rubric, t.initial_answer, a.out, keys=keys, plan=plan, concurrency=a.concurrency,
                                quota_gate=ProviderQuotaGate(), resume_provider_quota=a.resume_provider_quota,
                                identity_extra={"backbone": name, "seed": a.seed})
    result = asyncio.run(go())
    summary = {k: result.get(k) for k in ("status", "task_id", "reason", "message", "model_calls")}
    if result.get("top1"):
        summary["top1_score"] = result["top1"]["score"]
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if result["status"] == "complete" else 1


def cli():
    sys.exit(main())


if __name__ == "__main__":
    cli()
