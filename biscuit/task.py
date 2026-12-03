"""A task to run BISCUIT on, read from a JSON file.

{
  "id": "my_task",                                   # used in stored call keys
  "messages": [{"role": "user", "content": "..."}],  # the conversation; the answer continues its last user turn
  "reference_rubrics": [{"task": "...", "rubric": "..."}],   # expert rubrics of related tasks (never this task's own)
  "background": [{"url": "...", "title": "...", "text": "..."}],   # optional; retrieved from the web when missing
  "rubric": [...],                                   # optional initial rubric R0 (questions with criteria); written when missing
  "initial_answer": "..."                            # optional first answer; generated zero-shot when missing
}
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from skydiscover.evaluation.evaluation_result import EvaluationResult
from skydiscover.rubric_evolve.references import render_messages

ROLES = {"system", "user", "assistant"}


@dataclass
class Task:
    id: str
    messages: list
    reference_rubrics: list = field(default_factory=list)
    background: Optional[list] = None
    rubric: Optional[list] = None
    initial_answer: Optional[str] = None
    queries: list = field(default_factory=list)

    @property
    def text(self):
        """The task as one text, as the proposer, judge and R0 writer read it."""
        return render_messages(self.messages)

    @property
    def references(self):
        """Reference material in the layout the R0 writer and the judge read."""
        return {"examples": [{"source": r.get("source", f"reference_{i}"), "task": r["task"], "rubric": r["rubric"]}
                             for i, r in enumerate(self.reference_rubrics, 1)],
                "background": [{k: b[k] for k in ("url", "title", "text")} for b in self.background or []],
                "queries": list(self.queries)}

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        messages = data["messages"]
        if not messages or any(m.get("role") not in ROLES or not isinstance(m.get("content"), str) for m in messages):
            raise ValueError("messages must be a non-empty list of {role, content} with roles system, user or assistant")
        for r in data.get("reference_rubrics", []):
            if not isinstance(r.get("task"), str) or not isinstance(r.get("rubric"), str):
                raise ValueError("each reference rubric needs text fields 'task' and 'rubric'")
        return cls(id=str(data.get("id") or Path(path).stem), messages=messages,
                   reference_rubrics=data.get("reference_rubrics", []), background=data.get("background"),
                   rubric=data.get("rubric"), initial_answer=data.get("initial_answer"), queries=data.get("queries", []))

    def save(self, path):
        data = {"id": self.id, "messages": self.messages, "reference_rubrics": self.reference_rubrics,
                "background": self.background, "queries": self.queries, "rubric": self.rubric,
                "initial_answer": self.initial_answer}
        Path(path).write_text(json.dumps({k: v for k, v in data.items() if v is not None}, ensure_ascii=False, indent=1) + "\n")


class TextAnswerCheck:
    """The search's check before scoring: an empty answer is invalid; any other text goes to the rubric scorer."""

    async def evaluate_program(self, program_solution, program_id="", mode="train"):
        if not isinstance(program_solution, str) or not program_solution.strip():
            return EvaluationResult(metrics={"validity": 0.0}, artifacts={"error": "Empty answer"}, status="invalid_candidate")
        return EvaluationResult(metrics={"validity": 1.0}, artifacts={"diagnostic_evidence": {}})
