import math
from dataclasses import dataclass, field
from typing import Any, Dict, Literal


@dataclass
class EvaluationResult:
    """
    Result of program evaluation containing both metrics and optional artifacts
    """

    metrics: Dict[str, float]
    artifacts: Dict[str, Any] = field(default_factory=dict)

    # Pipeline-only data is deliberately excluded from Program artifacts and
    # from ``to_dict`` so it cannot affect official evaluator semantics.
    transient_artifacts: Dict[str, Any] = field(default_factory=dict)
    status: Literal["ok", "invalid_candidate", "scoring_error"] = "ok"

    @classmethod
    def from_dict(cls, metrics: Dict[str, float]) -> "EvaluationResult":
        declared = metrics.get("status")
        status = (
            declared
            if declared in ("invalid_candidate", "scoring_error")
            else "scoring_error" if "error" in metrics or metrics.get("timeout") else "ok"
        )
        return cls(metrics=metrics, status=status)

    @property
    def official_score_available(self) -> bool:
        """A completed official judgment, including an explicit invalid-candidate score."""
        if not isinstance(self.metrics, dict) or not isinstance(self.artifacts, dict):
            return False
        score = self.metrics.get("combined_score")
        if type(score) not in (int, float) or not math.isfinite(score):
            return False
        if self.status == "invalid_candidate":
            return True
        return (
            self.status == "ok"
            and "error" not in self.metrics
            and "error" not in self.artifacts
            and not self.metrics.get("timeout")
            and not self.metrics.get("disk_space_error")
            and self.artifacts.get("status", "success") in ("success", "ok")
            and self.artifacts.get("exit_code", "0") in ("0", 0)
        )

    def to_dict(self) -> Dict[str, Any]:
        result = dict(self.metrics)
        if self.status != "ok":
            result["status"] = self.status
        if self.artifacts:
            result["artifacts"] = self.artifacts
        return result
