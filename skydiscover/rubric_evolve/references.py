"""Reference material for R0 and the judge: expert rubrics written for other tasks of the same kind, and web
background retrieved from the task text alone (retrieve_background, select_background). r0_refs lays both out ahead
of the task in the R0 messages."""
import asyncio
import json
import math
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import httpx

from skydiscover.rubric_evolve.calls import ask_checked
from skydiscover.rubric_evolve.prompts import load


def render_messages(messages, limit=None):
    text = "\n\n".join(f'{m["role"]}: {m["content"]}' if len(messages) > 1 else m["content"] for m in messages)
    return text if limit is None or len(text) <= limit else text[:limit] + " ...[truncated]"


def r0_refs(refs):
    """Reference block that precedes the task in the R0 write and audit messages."""
    ex = refs["examples"]
    if not ex:   # no expert rubrics: web background only
        return load("background_head") + "\n\n".join(
            f'--- Source {i}: {k["title"]} ({k["url"]}) ---\n{k["text"]}' for i, k in enumerate(refs["background"], 1)) + "\n\n"
    block = "\n\n".join([load("r0_ref_head").format(n=len(ex))] + [
        f'--- Other task {i} ---\nTask:\n{e["task"]}\n\nExpert rubric:\n{e["rubric"]}' for i, e in enumerate(ex, 1)])
    background = load("background_head") + "\n\n".join(
        f'--- Source {i}: {k["title"]} ({k["url"]}) ---\n{k["text"]}' for i, k in enumerate(refs["background"], 1))
    return block + "\n\n" + background + "\n\n"


# ------------------------------------------------------------------ background retrieval
EXCLUDE = ["huggingface.co", "github.com", "githubusercontent.com", "gitee.com", "arxiv.org", "openreview.net",
           "semanticscholar.org", "researchgate.net", "paperswithcode.com", "kaggle.com", "openai.com", "scale.com",
           "labs.scale.com", "eqbench.com", "modelscope.cn", "zhihu.com", "csdn.net", "medium.com", "substack.com"]
BENCH_NAMES = re.compile(r"healthbench|prbench|plawbench|writingbench|eq-bench|professional reasoning bench", re.I)
N_QUERIES, PER_QUERY, KEEP, DOC_CHARS, CHUNK = 3, 5, 3, 6000, 800
STOP = set("the a an and or of to in on for with by is are be as at from that this what when how which not can may "
           "under vs versus site gov org com www de da do das dos e em para por com".split())
QUERY_SYSTEM = "You write web search queries."
QUERY_PROMPT = """Below is a task given to an AI assistant. An expert reviewer must decide what a good answer to this task has to contain.
Write {n} web search queries that would find authoritative professional sources for that decision: official standards, statutes and regulations, court or agency guidance, clinical guidelines, drug labels, or professional technical guidance.
Target the specific professional questions this task turns on. Do not search for grading rubrics, benchmarks, datasets or model answers.
Write each query in the language of the sources you want (for a Chinese-law task, write Chinese queries).
Reply with one JSON object only: {{"queries": ["...", "..."]}}

Task:
{task}"""


def ngrams(text, chinese):
    if chinese:
        t = re.sub(r"\s+", "", text)
        return {t[i:i + 15] for i in range(max(0, len(t) - 14))}
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + 8]) for i in range(max(0, len(w) - 7))}


def clean(text):
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)            # images
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)        # links -> their text
    lines = []
    for ln in text.splitlines():
        s = ln.strip(" \t*#>|-")
        if len(s) < 25 and not re.search(r"[一-鿿]{8}", s):   # menu items, table rules
            if lines and lines[-1] != "":
                lines.append("")
            continue
        lines.append(s)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def terms(text, chinese):
    if chinese:
        t = re.sub(r"[^一-鿿0-9]", "", text)
        return [t[i:i + 2] for i in range(len(t) - 1)]
    return [w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text.lower()) if len(w) > 2 and w not in STOP]


def passages(text, query, chinese):
    paras = []
    for p in re.split(r"\n\s*\n|\n", text):
        while len(p) > CHUNK:                       # PDFs and court opinions often come as one long line
            cut = max(p.rfind(". ", 0, CHUNK), p.rfind("。", 0, CHUNK), p.rfind("; ", 0, CHUNK))
            cut = cut + 1 if cut > CHUNK // 3 else CHUNK
            paras.append(p[:cut])
            p = p[cut:].lstrip()
        if p.strip():
            paras.append(p)
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > CHUNK:
            chunks.append(cur)
            cur = ""
        cur = (cur + "\n" + p) if cur else p
    if cur:
        chunks.append(cur)
    q = set(terms(query, chinese))
    sets = [set(terms(c, chinese)) & q for c in chunks]
    df = Counter(t for s in sets for t in s)
    n = len(chunks)
    score = [sum(math.log((n + 1) / (df[t] + 0.5)) for t in s) for s in sets]
    order = sorted(range(len(chunks)), key=lambda i: -score[i])
    chosen, total = [], 0
    for i in order:
        if score[i] <= 0 or total + len(chunks[i]) > DOC_CHARS:
            continue
        chosen.append(i)
        total += len(chunks[i])
    chosen.sort()
    out, prev = [], None
    for i in chosen:
        if prev is not None and i != prev + 1:
            out.append("[...]")
        out.append(chunks[i])
        prev = i
    return "\n".join(out)


def has_chinese(text):
    """Chinese when at least a fifth of the non-space characters are CJK ideographs."""
    chars = re.sub(r"\s", "", text)
    return bool(chars) and len(re.findall(r"[一-鿿]", chars)) >= 0.2 * len(chars)


async def retrieve_background(task_id, task_text, calls, tavily_key, out_raw):
    """Queries from the task text (one stored model call), Tavily search, up to 3 kept documents' matching passages."""
    data, _ = await ask_checked(calls, f"bg_query/{task_id}", QUERY_SYSTEM, QUERY_PROMPT.format(n=N_QUERIES, task=task_text),
                                lambda d: d if isinstance(d.get("queries"), list) and d["queries"]
                                and all(isinstance(q, str) and q.strip() for q in d["queries"]) else None)
    if data is None:
        raise ValueError("No usable search queries for " + task_id)
    queries = data["queries"][:N_QUERIES]
    out_raw = Path(out_raw)
    if out_raw.exists():
        responses = json.loads(out_raw.read_text())
    else:
        responses = []
        async with httpx.AsyncClient(timeout=120, headers={"Authorization": "Bearer " + tavily_key}) as tv:
            for q in queries:
                req = {"query": q[:400], "search_depth": "advanced", "max_results": PER_QUERY, "include_raw_content": True,
                       "exclude_domains": EXCLUDE}
                s = await tv.post("https://api.tavily.com/search", json=req)
                responses.append({"query": q, "request": req, "status": s.status_code,
                                  "body": s.json() if s.status_code < 400 else s.text[:2000]})
                await asyncio.sleep(1)
        out_raw.parent.mkdir(parents=True, exist_ok=True)
        out_raw.write_text(json.dumps(responses, ensure_ascii=False, indent=1))
    return {"queries": queries, **select_background(task_text, responses)}


def select_background(task_text, responses):
    """Up to 3 documents' query-matching passages from stored search responses. Each text is split by its own
    language, detected from the text itself."""
    results = [{"query": r["query"], **x} for r in responses if r["status"] < 400 for x in r["body"].get("results", [])]
    chinese = has_chinese(task_text)
    task_grams = ngrams(task_text, chinese)
    seen, cand, dropped = set(), [], []
    for x in sorted(results, key=lambda x: -(x.get("score") or 0)):
        url = x.get("url")
        if not url or url in seen:
            continue
        seen.add(url)
        full = clean(x.get("raw_content") or x.get("content") or "")
        if len(full) < 300:
            dropped.append({"url": url, "why": "too short"})
            continue
        grams = ngrams(full, chinese)
        share = len(task_grams & grams) / max(1, len(task_grams))
        if share > 0.2 or BENCH_NAMES.search(full):
            dropped.append({"url": url, "why": "benchmark copy", "task_share": round(share, 3)})
            continue
        text = passages(full, x["query"], has_chinese(x["query"]))
        if len(text) < 300:
            dropped.append({"url": url, "why": "no passage matches the queries"})
            continue
        own = has_chinese(full)                 # near-copies between kept documents, in the documents' language
        cand.append({"x": x, "url": url, "site": urlparse(url).netloc.removeprefix("www."), "full": full,
                     "grams": grams if own == chinese else ngrams(full, own), "text": text})
    near_copy = lambda a, b: len(a["grams"] & b["grams"]) > 0.5 * min(len(a["grams"]), len(b["grams"]))
    chosen = []
    for one_per_site in (True, False):      # other sites first; same-site documents only fill what is left
        for c in cand:
            if len(chosen) < KEEP and c not in chosen and not any(near_copy(c, k) for k in chosen) \
                    and not (one_per_site and c["site"] in {k["site"] for k in chosen}):
                chosen.append(c)
    for c in cand:
        if c not in chosen:
            dropped.append({"url": c["url"], "why": "copy of a kept document" if any(near_copy(c, k) for k in chosen)
                            else "beyond the 3 kept"})
    kept = [{"url": c["url"], "title": c["x"].get("title"), "query": c["x"]["query"], "score": c["x"].get("score"),
             "full_chars": len(c["full"]), "text": c["text"]} for c in chosen]
    return {"n_results": len(results), "kept": kept, "dropped": dropped,
            "errors": [{"query": r["query"], "status": r["status"]} for r in responses if r["status"] >= 400]}
