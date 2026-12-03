#!/usr/bin/env python3
"""Build BISCUIT task files for the tasks in benchmark_tasks/tasks.json from the public benchmark releases.

benchmark_tasks/tasks.json lists 60 tasks from five public benchmarks. For each task it gives the IDs of five other
tasks of the same benchmark, whose expert rubrics BISCUIT reads as reference rubrics, and the search queries and page
URLs of the task's web background. This script downloads the benchmark files and writes one task file per task:

    python scripts/build_benchmark_tasks.py --out tasks/     # then: python -m biscuit --task tasks/<id>.json --out runs/<id>

With TAVILY_API_KEY set, the background pages are fetched by URL and cut to the passages that match their query. A page
that no longer loads is left out and reported. Without the key, or with --no-background, the task files carry no
background and `python -m biscuit` searches the web itself. Reading PRBench needs pyarrow (pip install -e ".[build]").
"""
import argparse
import ast
import asyncio
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skydiscover.rubric_evolve import references as RF  # noqa: E402
from skydiscover.rubric_evolve.references import render_messages  # noqa: E402

PLAW = "https://raw.githubusercontent.com/SKYLENAGE-AI/PLawBench/f6ee07b36c1f4c0bfc2af8ca27183d3dd3175c56/"
PRB = "https://huggingface.co/datasets/ScaleAI/PRBench/resolve/01947c6ef913df518e6e52626a7b29f132b12d4f/data/"
SOURCES = {
    "writingbench.jsonl": ("https://raw.githubusercontent.com/X-PLUG/WritingBench/ae2d5176449b7b769815482641d35926f26793eb/"
                           "benchmark_query/benchmark_all.jsonl",
                           "18fee37c645166eb2e206b36366b2e354265b1e4201db2c86e759e825eaddcbe"),
    "healthbench.jsonl": ("https://openaipublic.blob.core.windows.net/simple-evals/healthbench/2025-05-07-06-14-12_oss_eval.jsonl",
                          "e99dd3c6372c10d6fcc5e385c5fae69d0dd40392dae56836ef9493ae324ecd2f"),
    "prbench_finance.parquet": (PRB + "finance-00000-of-00001.parquet",
                                "4e3d790d00eefdc9ec7090a2e19459e74c1788921c525b3d14ed0dbf1f155dc0"),
    "prbench_legal.parquet": (PRB + "legal-00000-of-00001.parquet",
                              "3d80ca175eaf5072880f33fd28e74a610ab99cc74e6c5b173d89312365a7c67f"),
    "plaw_case_analysis.jsonl": (PLAW + "practical_case_analysis_250.jsonl",
                                 "44a69190ba08f0a4b68ea208b57b403e6b7f9aa01b105cf0fc3a34c06f4a832e"),
    "plaw_consultation.json": (PLAW + "public_legal_consultation_18.json",
                               "7decbb5a14c6373e0c31310fa434936cb7c4465867cd631598fa994abbd7fa5e"),
    "plaw_plaintiff.json": (PLAW + "Plantiffs_Statement.json",
                            "59816a91bd54f0ccde2a679af3546ec98c28d5c1161bb5533584f7c9b054a77b"),
    "plaw_defendant.json": (PLAW + "Defendants_Statement.json",
                            "81bfe63337c3a05f89c8202a8fe81409ffc437c2b403484ceb1eeb74b4862b7b"),
    "plaw_prompt_generate.py": (PLAW + "prompt_generate.py",
                                "4a8cdb5f8b663539f611f4df01fddaf141af6cdd2c1e181637ae509e0413694e"),
}
EXAMPLE_CHARS = 1500
MIN_PASSAGE_CHARS = 300


def fetch(cache):
    """Path of each source file, downloaded into cache once and checked against its sha256."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, (url, sha) in SOURCES.items():
        path = cache / name
        if not path.exists():
            print("downloading", url, file=sys.stderr)
            tmp = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
                f.write(r.read())
            tmp.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"{path} does not match the pinned version (sha256 {sha}); delete it to download again")
        paths[name] = path
    return paths


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


class Sources:
    """The public benchmark rows, indexed by the task IDs used in benchmark_tasks/tasks.json."""

    def __init__(self, paths):
        self.wb = {f'writingbench_{r["index"]}': r for r in jsonl(paths["writingbench.jsonl"])}
        self.hb = {f'healthbench_{r["prompt_id"]}': r for r in jsonl(paths["healthbench.jsonl"])}
        import pyarrow.parquet as pq
        self.prb = {f'prbench_{split}_{r["task"]}': r for split in ("finance", "legal")
                    for r in pq.read_table(paths[f"prbench_{split}.parquet"]).to_pylist()}
        self.case = {f"plawbench_case_analysis_{i}": r for i, r in enumerate(jsonl(paths["plaw_case_analysis.jsonl"]))}
        self.plaw = {f'plawbench_legal_consultation_{r["id"]}': r for r in json.loads(paths["plaw_consultation.json"].read_text())}
        for kind in ("plaintiff", "defendant"):
            self.plaw.update({f'plawbench_{kind}_{r["id"]}': r for r in json.loads(paths[f"plaw_{kind}.json"].read_text())})
        tree = ast.parse(paths["plaw_prompt_generate.py"].read_text())
        self.templates = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                          and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("prompt_template_dict", "user_prompt_dict")}

    def messages(self, tid):
        """The task's conversation as the benchmark poses it."""
        if tid.startswith("writingbench_"):
            return [{"role": "user", "content": self.wb[tid]["query"]}]
        if tid.startswith("healthbench_"):
            return [{"role": m["role"], "content": m["content"]} for m in self.hb[tid]["prompt"]]
        if tid.startswith("prbench_"):
            row, out = self.prb[tid], []
            for i in range(10):
                prompt = row.get(f"prompt_{i}")
                if isinstance(prompt, str) and prompt.strip():
                    refs = row.get(f"reference_texts_{i}") or []
                    out.append({"role": "user", "content": "".join(f"Reference Text {j}:\n{t}\n\n" for j, t in enumerate(refs)) + prompt})
                response = row.get(f"response_{i}")
                if isinstance(response, str) and response.strip():
                    out.append({"role": "assistant", "content": response})
            return out
        system, user = self.templates["prompt_template_dict"], self.templates["user_prompt_dict"]
        if tid.startswith("plawbench_case_analysis_"):
            row = self.case[tid]
            return [{"role": "user", "content": system["case_analysis"]
                     + user["case_analysis"].format(context=row["context"], question=row["question"])}]
        kind = "legal_consultation" if tid.startswith("plawbench_legal_consultation_") else "document_generation"
        head = system["legal_consultation_mid" if kind == "legal_consultation" else kind]
        return [{"role": "user", "content": head + user[kind].format(question=self.plaw[tid]["conversation"])}]

    def reference(self, tid, ref):
        """Another task's prompt (cut to 1,500 characters) and its expert rubric, as R0 and the judge read them."""
        if tid.startswith("healthbench_"):
            r = self.hb["healthbench_" + ref]
            crit = "\n".join(f'- [{c["points"]:+g} points] {c["criterion"]}' for c in r["rubrics"] if "level:example" in c["tags"])
            return {"source": ref, "task": render_messages(r["prompt"], EXAMPLE_CHARS), "rubric": crit}
        if tid.startswith("writingbench_"):
            r = self.wb[ref]
            cl = ast.literal_eval(r["checklist"]) if isinstance(r["checklist"], str) else r["checklist"]
            return {"source": ref, "task": r["query"][:EXAMPLE_CHARS],
                    "rubric": "\n".join(f'- {c["name"]}: {c["criteria_description"]}' for c in cl)}
        if tid.startswith("prbench_"):
            r = self.prb[ref]
            prompts = [r[f"prompt_{i}"] for i in range(10) if isinstance(r.get(f"prompt_{i}"), str) and r[f"prompt_{i}"].strip()]
            lines = []
            for c in r["rubric"]:
                a = c["annotations"]
                weight = next((a[k] for k in a if k.endswith("_weight") and a[k] is not None), None)
                lines.append(f'- [{a.get("weight_class")}, {weight:+g}] {c["title"]}')
            return {"source": ref, "task": "\n\n".join(prompts)[:EXAMPLE_CHARS], "rubric": "\n".join(lines)}
        if tid.startswith("plawbench_case_analysis_"):
            r = self.case[ref]
            return {"source": ref, "task": (r["context"] + "\n\n" + r["question"])[:EXAMPLE_CHARS],
                    "rubric": "\n".join(f'- [{c["points"]} points] {c["criterion"]}' for c in r["rubrics"])}
        r = self.plaw[ref]
        return {"source": ref, "task": r["conversation"][:EXAMPLE_CHARS], "rubric": r.get("rubrics") or r["Rubrics"]}

    def task(self, entry):
        tid = entry["id"]
        refs = [self.reference(tid, ref) for ref in entry["reference_ids"]]
        if tid in {r["source"] for r in refs} or tid.removeprefix("healthbench_") in {r["source"] for r in refs}:
            raise ValueError("A task must not see its own rubric: " + tid)
        return {"id": tid, "messages": self.messages(tid), "reference_rubrics": refs}


async def background_for(entry, client, tavily_key, cache):
    """The task's background pages fetched again by URL, each cut to the passages matching its query. Returns the kept
    pages and the URLs that could not be used."""
    path = Path(cache) / "background" / f'{entry["id"]}.json'
    sources = entry["background_sources"]
    if path.exists():
        body = json.loads(path.read_text())
    else:
        r = await client.post("https://api.tavily.com/extract", headers={"Authorization": "Bearer " + tavily_key},
                              json={"urls": [s["url"] for s in sources], "extract_depth": "advanced"}, timeout=120)
        r.raise_for_status()
        body = r.json()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body, ensure_ascii=False))
    pages = {x["url"]: x.get("raw_content") or "" for x in body.get("results", [])}
    kept, missing = [], []
    for s in sources:
        text = RF.passages(RF.clean(pages.get(s["url"], "")), s["query"], RF.has_chinese(s["query"]))
        if len(text) < MIN_PASSAGE_CHARS:
            missing.append(s["url"])
        else:
            kept.append({"url": s["url"], "title": s["title"], "text": text})
    return kept, missing


async def add_background(tasks, entries, tavily_key, cache):
    async with httpx.AsyncClient() as client:
        for task, entry in zip(tasks, entries):
            task["background"], missing = await background_for(entry, client, tavily_key, cache)
            task["queries"] = entry["queries"]
            for url in missing:
                print(f'{entry["id"]}: page no longer usable, left out: {url}', file=sys.stderr)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="directory for the task files")
    p.add_argument("--cache", type=Path, default=ROOT / ".cache/benchmarks", help="where the benchmark files are kept")
    p.add_argument("--tasks", type=Path, default=ROOT / "benchmark_tasks/tasks.json")
    p.add_argument("--only", nargs="*", help="build only these task IDs")
    p.add_argument("--no-background", action="store_true", help="leave background out; python -m biscuit then searches")
    a = p.parse_args(argv)
    entries = json.loads(a.tasks.read_text())
    if a.only:
        entries = [e for e in entries if e["id"] in set(a.only)]
    sources = Sources(fetch(a.cache))
    tasks = [sources.task(e) for e in entries]
    key = os.environ.get("TAVILY_API_KEY")
    if not a.no_background and key:
        asyncio.run(add_background(tasks, entries, key, a.cache))
    elif not a.no_background:
        print("TAVILY_API_KEY not set: task files carry no background", file=sys.stderr)
    a.out.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        (a.out / f'{task["id"]}.json').write_text(json.dumps(task, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {len(entries)} task files to {a.out}")


if __name__ == "__main__":
    main()
