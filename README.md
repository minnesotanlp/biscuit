<div align="center">

## Breaking the Rubric Ceiling: BiLevel Solution-Rubric Co-Evolution for Non-Verifiable Tasks

**[Jingcheng Liang](https://leo-leung04.github.io/) · [Seungyeon Jwa](https://seungyeonlj.github.io/) · [Zhecheng Sheng](https://epsilonzc.github.io/) · [Shuyu Gan](https://shuyugan.github.io/) · [Dongyeop Kang](https://dykang.github.io/)**<br>
University of Minnesota · Seoul National University

**Status:** active · **Lead:** [Jingcheng Liang](https://leo-leung04.github.io/) · **Area:** evaluation · **Paper:** [arXiv:2612.05418](https://arxiv.org/abs/2612.05418)

<p>
  <a href="https://arxiv.org/abs/2612.05418"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.05418-b31b1b.svg"></a>
  <a href="https://minnesotanlp.github.io/biscuit/"><img alt="Website" src="https://img.shields.io/badge/Website-BISCUIT-6c5dab.svg"></a>
  <a href="https://github.com/minnesotanlp/biscuit"><img alt="Code" src="https://img.shields.io/badge/Code-GitHub-24292f.svg"></a>
</p>

<img src="docs/static/images/method.png" alt="Overview of BISCUIT: setup, the inner solution evolution and outer rubric evolution, and the timeline of one task" width="100%">

</div>

## Abstract

LLM-driven evolutionary search has achieved substantial progress on open-ended tasks with computable objectives. For
non-verifiable open-ended tasks, however, solution quality cannot be measured directly, motivating the use of
natural-language rubrics for evaluation. Defining an adequate rubric before search begins is difficult, as task
descriptions may leave important quality dimensions unspecified. Even an initially useful rubric may lose
discriminative power as the population improves: candidates can satisfy its criteria similarly well while still
differing meaningfully in quality, a problem we refer to as the *rubric ceiling*. We introduce **BISCUIT**, a bilevel
framework that co-evolves candidate solutions and their evaluation rubric. The search optimizes solutions under the
current rubric. At fixed intervals, a proposer analyzes patterns in the scored population to locate criteria that have
become uninformative, and an independent judge screens proposed modifications against external domain references,
adopting revisions that maintain or improve rubric quality. The revised rubric then guides the next phase of search.
We evaluate BISCUIT on 60 tasks from five benchmarks spanning professional writing, healthcare, legal practice, and
financial analysis. Across two backbone models, BISCUIT achieves the highest average official score, outperforming
the strongest evolutionary baseline by 3.4 and 3.1 points. The advantage persists at equal budget.

BISCUIT is built on [SkyDiscover](https://skydiscover-ai.github.io/blog.html) (Liu et al., CAIS 2026) and uses its
OpenEvolve-style search for the answers.

## Repository structure

| Path | What it does |
|---|---|
| `biscuit/` | entry point (`__main__.py`), task file (`task.py`), run settings (`config.py`), input preparation (`r0.py`), the search loop with rubric stages (`engine.py`) |
| `skydiscover/rubric_evolve/` | the rubric-evolution stage: proposer, judge, rubric format, reference material and prompts; `store.py` keeps every model call so a run can resume |
| `skydiscover/evaluation/rubric.py` | the rubric scorer used inside the search |
| `skydiscover/` (rest) | the SkyDiscover framework |
| `benchmark_tasks/tasks.json` | 60 tasks from five public benchmarks, with their reference tasks and background sources |
| `scripts/build_benchmark_tasks.py` | turns `benchmark_tasks/tasks.json` into task files |
| `tests/` | unit tests and end-to-end tests with a scripted model |
| `docs/` | the project page |

## Install

Python 3.10 to 3.13.

```bash
pip install -e .            # add [build] to build the benchmark tasks: pip install -e ".[build]"
```

API keys are read from the environment:

| Variable | Used for |
|---|---|
| `DEEPSEEK_API_KEY` | the default backbone (DeepSeek API) |
| `OPENROUTER_API_KEY` | `--backbone gpt-oss-120b`, or any `--model` served through OpenRouter |
| `TAVILY_API_KEY` | web background, when the task file does not provide it |

Keys are never written to the output directory.

To run the tests:

```bash
pip install -e ".[dev]" && pytest
```

## Run on a task

A task is a JSON file:

```json
{
  "id": "deposit_dispute",
  "messages": [{"role": "user", "content": "My landlord kept my whole deposit ..."}],
  "reference_rubrics": [{"task": "another task of the same kind", "rubric": "- criterion\n- criterion"}],
  "background": [{"url": "https://...", "title": "...", "text": "..."}],
  "rubric": null,
  "initial_answer": null
}
```

Only `messages` is required. `reference_rubrics` are expert rubrics written for *other* tasks of the same kind (never
the task's own); the initial rubric writer and the judge read them as examples of what experts check.
`background`, the initial rubric `rubric` and the first answer `initial_answer` are prepared when missing (see below).

```bash
python -m biscuit --task task.json --out runs/deposit_dispute
```

Missing inputs are prepared first:

1. **Background**: three search queries are written from the task text, searched with Tavily, and up to three pages'
   matching passages are kept. Pages that copy the task or name a benchmark are dropped.
2. **Initial rubric R0**: written from the task, the reference rubrics and the background, then audited once.
3. **First answer**: a zero-shot answer from the backbone.

Then the search runs: 70 answer generations, a rubric-evolution stage after every 12 generations (none in the last 10),
up to three rubric revisions per stage. Every model call is stored as it returns, so rerunning the same command resumes
an interrupted run from the stored calls.

Other models: `--backbone gpt-oss-120b` (GPT-OSS-120B through OpenRouter), or any OpenRouter model with
`--model <name> --provider <provider>`. One model serves every role (answer generator, scorer, proposer, judge).
`--prepare-backbone deepseek` has DeepSeek prepare the missing inputs (search queries, R0, first answer) while
another model runs the search.
`python -m biscuit --help` lists the remaining options.

### Outputs

| File | Content |
|---|---|
| `top1.md` | the final answer: the best answer under the final rubric |
| `top10.json` | the ten best distinct answers under the final rubric, with their text |
| `ranking.json` | every scored answer ranked under the final rubric (candidate id, generation, score, sha256); repeated texts appear once per candidate |
| `final_rubric.json` | the final rubric |
| `rubric_versions.json` | every rubric version, from R0 on |
| `result.json` | run status and number of model calls |
| `task.json` | the task with its prepared background, R0 and first answer |
| `prepare/`, `study/`, `solution/` | stored model calls and search state, used to resume |

## Running on public benchmarks

`benchmark_tasks/tasks.json` lists 60 tasks, 12 from each of [WritingBench](https://github.com/X-PLUG/WritingBench),
[HealthBench](https://github.com/openai/simple-evals), [PLawBench](https://github.com/SKYLENAGE-AI/PLawBench), and the
Finance and Legal splits of [PRBench](https://huggingface.co/datasets/ScaleAI/PRBench). For each task it gives five other tasks of the same benchmark whose expert rubrics serve as reference
rubrics, and the web pages used as background. `scripts/build_benchmark_tasks.py` downloads the benchmarks and writes
one task file per task:

```bash
pip install -e ".[build]"
python scripts/build_benchmark_tasks.py --out tasks/
python -m biscuit --task tasks/healthbench_47c18c3f-4ced-4e61-b070-67c614a07692.json --out runs/hb47
# GPT-OSS-120B as the backbone, with DeepSeek preparing the inputs
python -m biscuit --task tasks/healthbench_47c18c3f-4ced-4e61-b070-67c614a07692.json --out runs/hb47_oss \
    --backbone gpt-oss-120b --prepare-backbone deepseek
```

With `TAVILY_API_KEY` set, the script fetches the listed background pages; otherwise BISCUIT searches for background
itself. To grade the final answers with a benchmark's official evaluator, use that benchmark's own release.

## Citation

```bibtex
@misc{liang2026breaking,
  title         = {Breaking the Rubric Ceiling: BiLevel Solution-Rubric Co-Evolution for Non-Verifiable Tasks},
  author        = {Liang, Jingcheng and Jwa, Seungyeon and Sheng, Zhecheng and Gan, Shuyu and Kang, Dongyeop},
  year          = {2026},
  eprint        = {2612.05418},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.05418}
}
```

## License

Apache-2.0, as SkyDiscover. See `LICENSE`.
