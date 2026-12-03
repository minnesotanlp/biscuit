"""Default search configuration for one plain-text task: the native OpenEvolve config, the open-ended task settings,
the role budgets, the backbone, the answer template and generator system message, and the scorer settings."""
import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from skydiscover.config import Config

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "default_config.yaml"
TEMPLATES = HERE / "templates" / "default"
OPENROUTER = "https://openrouter.ai/api/v1"


@dataclass(frozen=True)
class Backbone:
    """The model for every role (generator, scorer, proposer, judge).

    `provider` is None for the DeepSeek API itself; otherwise the model is served by OpenRouter from that one provider,
    with no fallback. `omit_temperature` is for models that refuse a temperature."""
    name: str = "deepseek-flash"
    api_base: str = "https://api.deepseek.com"
    provider: Optional[str] = None
    omit_temperature: bool = False
    key_env: str = "DEEPSEEK_API_KEY"


# Built-in backbones, selected with --backbone.
BACKBONES = {
    "deepseek": Backbone(),
    "gpt-oss-120b": Backbone("openai/gpt-oss-120b", OPENROUTER, "deepinfra/bf16", False, "OPENROUTER_API_KEY"),
}


def openrouter_backbone(name, provider, omit_temperature=False):
    return Backbone(name, OPENROUTER, provider, omit_temperature, "OPENROUTER_API_KEY")


def _apply_backbone(config, backbone, api_key):
    """Point every model role at an OpenRouter backbone (the DeepSeek API, as loaded, is left unchanged)."""
    if backbone.provider is None:
        return
    models = config.llm.models + config.llm.evaluator_models + config.llm.guide_models + config.rubric.scorer_models
    for model in {id(m): m for m in models}.values():
        model.name, model.api_base, model.api_key = backbone.name, backbone.api_base, api_key
        model.extra_body = {"provider": {"only": [backbone.provider], "allow_fallbacks": False, "require_parameters": True}}
        model.reasoning_param, model.omit_temperature = "openrouter", backbone.omit_temperature
    config.llm.api_base, config.llm.api_key = backbone.api_base, api_key


def _base_config(messages, api_key):
    data = yaml.safe_load(DEFAULT_CONFIG.read_text())
    model = {
        "name": "deepseek-flash",
        "api_base": "https://api.deepseek.com",
        "api_key": api_key,
        "weight": 1.0,
        "reasoning_effort": "high",
        "retries": 0,
        "single_request": True,
        "timeout": 600,
    }
    data["llm"].update(models=[copy.deepcopy(model)], api_base=model["api_base"], api_key=api_key,
                       reasoning_effort="high", retries=0)
    data.update(max_parallel_iterations=1, monitor={"enabled": False})
    data["evaluator"].update(timeout=60, max_retries=0, cascade_evaluation=False, inject_evaluator_context=False)
    data["rubric"] = {
        "enabled": True,
        "max_tokens": 8192,
        "max_attempts": 3,
        "reasoning_effort": "high",
        "scorer_models": [{**model, "max_tokens": 8192}],
    }
    data.update(language="text", file_suffix=".txt", diff_based_generation=False)
    data["llm"]["max_tokens"] = 16384
    data["prompt"] = {
        "system_message": "Write a complete answer to the original task. Use the supplied evaluation feedback to improve it "
                          "while preserving its strengths.",
        "task_messages": messages,
        "user_template": "full_answer_user_message",
    }
    return Config.from_dict(data)


SEED = 42
MAX_TOKENS = 65536                  # output cap of every call, reasoning included
SCORER_REASONING_EFFORT = "low"     # the other roles use "high"


def _budgets(cfg):
    """Token and reasoning budgets per role; the native search mechanics are not retuned."""
    cfg.random_seed = SEED
    cfg.search.database.random_seed = SEED
    cfg.max_parallel_iterations = 1
    cfg.context_builder.suggest_simplification_after_chars = None
    cfg.context_builder.full_evaluation_feedback = True
    cfg.llm.max_tokens = cfg.rubric.max_tokens = MAX_TOKENS
    cfg.rubric.reasoning_effort = SCORER_REASONING_EFFORT
    cfg.rubric.score_repeats = 1
    for model in cfg.llm.models + cfg.rubric.scorer_models:
        model.max_tokens = MAX_TOKENS
    for model in cfg.rubric.scorer_models:
        model.reasoning_effort = SCORER_REASONING_EFFORT


def build_config(messages, api_key, *, backbone=BACKBONES["deepseek"], generations=70, seed=None):
    """The search config for a task given as chat messages. `seed` None keeps the default seed (42)."""
    messages = copy.deepcopy(messages)
    cfg = _base_config(messages, api_key)
    _apply_backbone(cfg, backbone, api_key)
    _budgets(cfg)
    cfg.context_builder.template_dir = str(TEMPLATES)
    cfg.context_builder.user_template = "full_answer_user_message"
    cfg.context_builder.system_message = (
        "Optimize the final assistant answer to the original conversation below. The candidate is plain text, not executable code. "
        "Preserve the original facts, substantive requirements and context. Return only the complete revised answer, preserving the original task format. "
        # The shared task/rubric priorities are added by render_for_generator.
        + "\nORIGINAL TASK:\n"
        + json.dumps({"messages": messages}, ensure_ascii=False)
        + "\n\nDOMAIN ADAPTER: The editable candidate is the final assistant ANSWER, not a reusable prompt or executable program. "
        "Labels such as current prompt/program in search templates refer to that answer. Return the complete answer to the original "
        "final user turn, preserving its language and constraints."
    )
    cfg.context_builder.task_messages = []  # Original roles/content are preserved in the system message above.
    cfg.rubric.task_statement = {"messages": copy.deepcopy(messages)}
    cfg.rubric.candidate_scoring_failure_policy = "stop"
    for model in cfg.rubric.scorer_models:
        model.temperature = 0.7
    # An answer whose scorer replies stay unreadable through every attempt is scored again from scratch, at most twice.
    cfg.rubric.format_failure_rounds = 2
    if seed is not None:
        cfg.search.database.random_seed = seed
    cfg.max_iterations = generations
    return cfg
