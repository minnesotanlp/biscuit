"""Contracts for official prompt semantics plus named rubric context."""

from skydiscover.config import Config
from skydiscover.context_builder.default import DefaultContextBuilder
from skydiscover.search.base_database import Program


def _program(program_id: str, score: float, sum_radii: float) -> Program:
    return Program(
        id=program_id,
        solution=f"def candidate_{program_id}():\n    return 1\n",
        metrics={
            "combined_score": score,
            "validity": 1.0,
            "sum_radii": sum_radii,
            "rubric_geometry": score,
        },
        metadata={"changes": "geometric change"},
        artifacts={"feedback": "official evaluator feedback"},
    )


def test_official_prompt_instructions_metrics_artifacts_and_trend_are_preserved():
    config = Config.from_dict(
        {
            "language": "python",
            "diff_based_generation": True,
            "prompt": {"system_message": "Improve the candidate."},
        }
    )
    builder = DefaultContextBuilder(config)
    parent = _program("parent", 0.7, 2.3)
    previous = _program("previous", 0.6, 2.4)

    prompt = builder.build_prompt(
        current_program=parent,
        context={
            "program_metrics": parent.metrics,
            "previous_programs": [previous],
        },
    )["user"]

    assert "COMBINED_SCORE" in prompt
    assert "similar combined_score" in prompt
    assert "suggest multiple changes" in prompt
    assert "exactly one localized conceptual mutation" not in prompt.lower()
    assert "Combined score improved: 0.6000 → 0.7000" in prompt
    assert "sum_radii" in prompt
    assert "validity" in prompt
    assert "rubric_geometry" in prompt
    assert "official evaluator feedback" in prompt
    assert config.context_builder.suggest_simplification_after_chars == 500


def test_named_rubric_context_replaces_in_place():
    config = Config.from_dict(
        {
            "language": "python",
            "prompt": {"system_message": "Official task statement."},
        }
    )
    builder = DefaultContextBuilder(config)

    builder.set_system_context("rubric", "Old rubric definition.")
    assert "Old rubric definition." in builder._get_system_message()

    builder.set_system_context("rubric", "New rubric definition.")
    system_message = builder._get_system_message()
    assert system_message.startswith("Official task statement.")
    assert "Old rubric definition." not in system_message
    assert system_message.count("New rubric definition.") == 1
