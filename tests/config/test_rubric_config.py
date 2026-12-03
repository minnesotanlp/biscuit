from pathlib import Path

import pytest

from skydiscover.config import Config, RubricConfig


def test_rubric_is_disabled_by_default():
    assert RubricConfig().enabled is False
    assert RubricConfig().path is None


def test_config_parses_minimal_rubric_block():
    config = Config.from_dict({"rubric": {"path": "rubric.yaml"}})

    assert config.rubric.path == "rubric.yaml"
    assert config.rubric.enabled is False
    assert config.to_dict()["rubric"] == {
        "enabled": False,
        "path": "rubric.yaml",
        "scorer_models": [],
        "max_attempts": 3,
        "max_tokens": 8192,
        "reasoning_effort": "high",
        "score_repeats": 1,
        "candidate_scoring_failure_policy": "stop",
        "task_statement": None,
    }


def test_yaml_resolves_rubric_path_relative_to_config(tmp_path: Path):
    rubric_path = tmp_path / "rubric.yaml"
    rubric_path.write_text("criteria: []\n")
    config_path = tmp_path / "config.yaml"
    config_path.write_text("rubric:\n  path: rubric.yaml\n")

    config = Config.from_yaml(config_path)

    assert config.rubric.path == str(rubric_path.resolve())


@pytest.mark.parametrize("attempts", [0, 4, True, 2.5])
def test_rubric_retry_limit_cannot_be_exceeded(attempts):
    with pytest.raises(ValueError, match="max_attempts"):
        Config.from_dict({"rubric": {"max_attempts": attempts}})


def test_scorer_configuration_round_trips():
    original = Config.from_dict(
        {"rubric": {"max_attempts": 2, "max_tokens": 4096, "reasoning_effort": "high"}}
    )
    restored = Config.from_dict(original.to_dict())
    assert restored.rubric == original.rubric
