"""Base LLM interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class LLMUsage:
    """Usage metadata reported by an LLM provider."""

    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    cached_input_tokens: Optional[int] = None
    reasoning_output_tokens: Optional[int] = None
    cost_usd: Optional[float] = None

    def to_dict(self) -> Dict[str, Optional[int | float]]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "reasoning_output_tokens": self.reasoning_output_tokens,
            "cost_usd": self.cost_usd,
        }


@dataclass(frozen=True)
class TokenProbability:
    """One provider-reported token probability; bytes preserve token boundaries."""

    token: str
    logprob: float
    bytes: Optional[Tuple[int, ...]] = None


@dataclass(frozen=True)
class TokenLogprob(TokenProbability):
    """An emitted token and its alternatives at the same output position."""

    top_logprobs: Tuple[TokenProbability, ...] = ()


@dataclass
class LLMResponse:
    """Response from an LLM generation call.

    text: generated text content.
    image_path: path to generated image file, or None for text-only.
    """

    text: str = ""
    image_path: Optional[str] = None
    usage: Optional[LLMUsage] = None
    logprobs: Optional[List[TokenLogprob]] = None
    finish_reason: Optional[str] = None
    response_id: Optional[str] = None
    model: Optional[str] = None
    system_fingerprint: Optional[str] = None


class LLMInterface(ABC):
    """Abstract base for LLM backends.

    Subclass this and implement generate() to add a new LLM provider.
    """

    @abstractmethod
    async def generate(
        self, system_message: str, messages: List[Dict[str, Any]], **kwargs
    ) -> LLMResponse:
        """Generate a response from the LLM.

        Args:
            system_message: system prompt string.
            messages: conversation history as list of {role, content} dicts.
            **kwargs: backend-specific options (e.g. image_output=True for
                image generation, output_dir, program_id, temperature).

        Returns:
            LLMResponse with text and optional image_path.
        """
        pass
