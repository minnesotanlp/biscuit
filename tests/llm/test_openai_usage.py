"""Offline tests for OpenAI-compatible usage normalization."""

from types import SimpleNamespace

from skydiscover.llm.openai import _extract_usage


def test_extracts_chat_completions_usage():
    response = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=120,
            completion_tokens=30,
            total_tokens=150,
            prompt_tokens_details=SimpleNamespace(cached_tokens=40),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=10),
        )
    )

    usage = _extract_usage(response)

    assert usage.to_dict() == {
        "input_tokens": 120,
        "output_tokens": 30,
        "total_tokens": 150,
        "cached_input_tokens": 40,
        "reasoning_output_tokens": 10,
        "cost_usd": None,
    }


def test_extracts_responses_usage_and_provider_reported_cost():
    response = {
        "usage": {
            "input_tokens": 80,
            "output_tokens": 20,
            "total_tokens": 100,
            "input_tokens_details": {"cached_tokens": 25},
            "output_tokens_details": {"reasoning_tokens": 7},
            "cost_usd": 0.0123,
        }
    }

    usage = _extract_usage(response)

    assert usage.to_dict() == {
        "input_tokens": 80,
        "output_tokens": 20,
        "total_tokens": 100,
        "cached_input_tokens": 25,
        "reasoning_output_tokens": 7,
        "cost_usd": 0.0123,
    }


def test_missing_usage_is_not_reported_as_zero():
    assert _extract_usage(SimpleNamespace()) is None
