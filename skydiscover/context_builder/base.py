"""Base context builder interface."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Union

from skydiscover.config import Config
from skydiscover.search.base_database import Program


class ContextBuilder(ABC):
    """Abstract base for building LLM prompts.

    Subclass this and implement build_prompt(). Each subclass sets up its
    own template_manager and any other resources it needs.
    """

    def __init__(self, config: Config):
        self.config = config
        self.context_config = config.context_builder

        self._system_context: Dict[str, str] = {}

    def set_system_context(self, name: str, text: str) -> None:
        """Set or clear one named run-level context block."""
        text = text.strip()
        if text:
            self._system_context[name] = text
        else:
            self._system_context.pop(name, None)

    def append_system_context(self, system_message: str) -> str:
        blocks = [system_message, *self._system_context.values()]
        return "\n\n".join(block for block in blocks if block)

    @abstractmethod
    def build_prompt(
        self,
        current_program: Union[Program, Dict[str, Program]],
        context: Dict[str, Any] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Build a prompt for the LLM.

        Args:
            current_program: Program or {info: Program} to evolve from.
                When a dict, the key is additional context about the program.
            context: optional dict with keys such as program_metrics,
                other_context_programs, etc.

        Returns:
            Dict with "system" and "user" keys containing prompt strings.
        """
        pass
