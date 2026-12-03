"""OpenRouter backbones: every request pins the provider, carries the reasoning effort in OpenRouter's
reasoning field, and omits temperature for a model that rejects it; a DeepSeek request is unchanged."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import openai

from skydiscover.config import LLMModelConfig
from skydiscover.evaluation.rubric import RubricDefinition, RubricEvaluator
from skydiscover.llm.openai import OpenAILLM
from skydiscover.rubric_evolve.store import model_identity


def fake_reply():
    choice = SimpleNamespace(message=SimpleNamespace(content="C"), finish_reason="stop", logprobs=None)
    return SimpleNamespace(id="response-id", model="deepseek-flash", system_fingerprint="fingerprint", usage=None,
                           choices=[choice])

PIN = {"provider": {"only": ["openai"], "allow_fallbacks": False, "require_parameters": True}}


def sent(monkeypatch, cfg, **kwargs):
    create = Mock(return_value=fake_reply())
    client = Mock()
    client.chat.completions.create = create
    client.with_options.return_value = client
    monkeypatch.setattr(openai, "OpenAI", Mock(return_value=client))
    llm = OpenAILLM(cfg)
    asyncio.run(llm.generate("system", [{"role": "user", "content": "hi"}], **kwargs))
    return create.call_args.kwargs


def openrouter(**extra):
    return LLMModelConfig(name="openai/gpt-6-luna", api_base="https://openrouter.ai/api/v1", api_key="k", temperature=0.7,
                          reasoning_effort="high", max_tokens=100, extra_body=PIN, reasoning_param="openrouter", **extra)


def test_openrouter_request_pins_provider_and_sends_reasoning_in_its_field(monkeypatch):
    cfg = openrouter(omit_temperature=True)
    params = sent(monkeypatch, cfg, reasoning_effort="low", temperature=0.2)
    assert "temperature" not in params and "reasoning_effort" not in params
    assert params["extra_body"] == {**PIN, "reasoning": {"effort": "low"}}
    assert params["model"] == "openai/gpt-6-luna" and params["max_tokens"] == 100
    assert cfg.extra_body == PIN                            # the configured body is not mutated by a request


def test_openrouter_model_with_temperature_keeps_it_and_merges_a_call_body(monkeypatch):
    params = sent(monkeypatch, openrouter(), extra_body={"usage": {"include": True}})
    assert params["temperature"] == 0.7 and "reasoning_effort" not in params
    assert params["extra_body"] == {**PIN, "reasoning": {"effort": "high"}, "usage": {"include": True}}


def test_routed_request_leaves_out_a_false_logprobs_and_keeps_a_true_one(monkeypatch):
    """The scorer always passes logprobs=False; with require_parameters, OpenRouter would then only route to providers
    that support logprobs, which gpt-6-luna's do not. False asks for nothing, so a routed request leaves it out."""
    assert "logprobs" not in sent(monkeypatch, openrouter(omit_temperature=True), logprobs=False)
    assert sent(monkeypatch, openrouter(), logprobs=True)["logprobs"] is True


def test_deepseek_request_is_unchanged(monkeypatch):
    cfg = LLMModelConfig(name="deepseek-flash", api_base="https://api.deepseek.com", api_key="k", temperature=0.7,
                         reasoning_effort="high", max_tokens=100)
    params = sent(monkeypatch, cfg, logprobs=False)
    assert params["temperature"] == 0.7 and params["reasoning_effort"] == "high" and "extra_body" not in params
    assert params["logprobs"] is False


def test_backbone_settings_enter_cache_identities_only_when_set():
    deepseek = LLMModelConfig(name="deepseek-flash", api_base="https://api.deepseek.com", temperature=0.7)
    pool = Mock(models_cfg=[deepseek])
    plain = RubricEvaluator(RubricDefinition.from_mapping({"criteria": [{"name": "a", "description": "b", "weight": 1,
                                                                         "assessment": {"type": "binary", "predicate": "p",
                                                                                        "expected": True}}]}), pool)
    assert set(plain._model_settings()[0]) == {"name", "weight", "temperature", "top_p", "max_tokens", "reasoning_effort",
                                               "timeout", "api_base_fingerprint", "api_base"}
    assert "extra_body" not in model_identity([deepseek])[0]
    luna = openrouter(omit_temperature=True)
    pool.models_cfg = [luna]
    got = plain._model_settings()[0]
    assert got["extra_body"] == PIN and got["reasoning_param"] == "openrouter" and got["omit_temperature"] is True
    ident = model_identity([luna])[0]
    assert ident["extra_body"] == PIN and ident["omit_temperature"] is True
