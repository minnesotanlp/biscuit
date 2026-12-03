"""OpenAI-compatible LLM backend (Chat Completions + Responses API)."""

import asyncio
import base64
import copy
import logging
import os
import tempfile
import uuid as _uuid
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import openai

from skydiscover.config import LLMModelConfig
from skydiscover.llm.base import LLMInterface, LLMResponse, LLMUsage, TokenLogprob, TokenProbability
from skydiscover.llm.responses_utils import (
    convert_messages_to_responses_input,
    extract_responses_output,
)

logger = logging.getLogger("skydiscover.llm")

REASONING_MODEL_PREFIXES = (
    "o1-",
    "o1",
    "o3-",
    "o3",
    "o4-",
    "gpt-5-",
    "gpt-5",
    "gpt-oss-120b",
    "gpt-oss-20b",
)

GOOGLE_AI_STUDIO_DOMAIN = "generativelanguage.googleapis.com"

_OPENAI_API_PREFIXES = (
    "https://api.openai.com",
    "https://eu.api.openai.com",
    "https://apac.api.openai.com",
)


def _field(value: Any, name: str) -> Any:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _first_field(value: Any, *names: str) -> Any:
    for name in names:
        result = _field(value, name)
        if result is not None:
            return result
    return None


def _optional_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_usage(response: Any) -> Optional[LLMUsage]:
    """Normalize Chat Completions or Responses usage without estimating cost."""
    usage = _field(response, "usage")
    if usage is None:
        return None

    input_details = _first_field(usage, "input_tokens_details", "prompt_tokens_details")
    output_details = _first_field(usage, "output_tokens_details", "completion_tokens_details")
    normalized = LLMUsage(
        input_tokens=_optional_int(_first_field(usage, "input_tokens", "prompt_tokens")),
        output_tokens=_optional_int(_first_field(usage, "output_tokens", "completion_tokens")),
        total_tokens=_optional_int(_field(usage, "total_tokens")),
        cached_input_tokens=_optional_int(_field(input_details, "cached_tokens")),
        reasoning_output_tokens=_optional_int(_field(output_details, "reasoning_tokens")),
        cost_usd=_optional_float(_first_field(usage, "cost_usd", "total_cost_usd", "cost")),
    )
    if all(value is None for value in normalized.to_dict().values()):
        return None
    return normalized


def _extract_logprobs(choice: Any) -> Optional[List[TokenLogprob]]:
    positions = _field(_field(choice, "logprobs"), "content")
    if positions is None:
        return None

    def fields(token):
        raw_bytes = _field(token, "bytes")
        return dict(
            token=_field(token, "token"),
            logprob=_field(token, "logprob"),
            bytes=tuple(raw_bytes) if raw_bytes is not None else None,
        )

    return [
        TokenLogprob(
            **fields(position),
            top_logprobs=tuple(
                TokenProbability(**fields(token))
                for token in (_field(position, "top_logprobs") or [])
            ),
        )
        for position in positions
    ]


def is_openai_reasoning_model(model_name: str, api_base: str) -> bool:
    """Check if a model is an OpenAI reasoning model requiring special parameters."""
    api_base_lower = (api_base or "").lower()
    is_openai_api = (
        any(api_base_lower.startswith(p) for p in _OPENAI_API_PREFIXES)
        or ".openai.azure.com" in api_base_lower
    )
    return is_openai_api and model_name.lower().startswith(REASONING_MODEL_PREFIXES)


class OpenAILLM(LLMInterface):
    """LLM backend using OpenAI-compatible APIs (Chat Completions + Responses)."""

    def __init__(self, model_cfg: Optional[LLMModelConfig] = None):
        self.model = model_cfg.name
        self.temperature = model_cfg.temperature
        self.top_p = model_cfg.top_p
        self.max_tokens = model_cfg.max_tokens
        self.timeout = model_cfg.timeout
        self.retries = model_cfg.retries
        self.retry_delay = model_cfg.retry_delay
        self.single_request = bool(model_cfg.single_request)
        self.api_base = model_cfg.api_base
        self.api_key = model_cfg.api_key
        self.reasoning_effort = getattr(model_cfg, "reasoning_effort", None)
        self.extra_body = copy.deepcopy(getattr(model_cfg, "extra_body", None))
        self.reasoning_param = getattr(model_cfg, "reasoning_param", None)
        self.omit_temperature = bool(getattr(model_cfg, "omit_temperature", False))

        max_retries = self.retries if self.retries is not None else 0
        is_azure = self.api_base and ".openai.azure.com" in self.api_base.lower()

        if is_azure:
            parsed_url = urlparse(self.api_base)
            azure_endpoint = f"{parsed_url.scheme}://{parsed_url.netloc}"
            query_params = parse_qs(parsed_url.query)
            api_version = query_params.get("api-version", ["2024-12-01-preview"])[0]

            self.client = openai.AzureOpenAI(
                azure_endpoint=azure_endpoint,
                api_key=self.api_key,
                api_version=api_version,
                timeout=self.timeout,
                max_retries=max_retries,
            )
        else:
            self.client = openai.OpenAI(
                api_key=self.api_key,
                base_url=self.api_base,
                timeout=self.timeout,
                max_retries=max_retries,
            )

        if not hasattr(logger, "_initialized_models"):
            logger._initialized_models = set()
        if self.model not in logger._initialized_models:
            api_base_str = (self.api_base or "").lower()
            if is_azure:
                provider = "AzureOpenAI"
            elif GOOGLE_AI_STUDIO_DOMAIN in api_base_str:
                provider = "Gemini"
            elif "api.anthropic.com" in api_base_str:
                provider = "Anthropic"
            elif "api.deepseek.com" in api_base_str:
                provider = "DeepSeek"
            elif "api.mistral.ai" in api_base_str:
                provider = "Mistral"
            else:
                provider = "OpenAI"
            logger.info(f"{provider} LLM: {self.model}")
            logger._initialized_models.add(self.model)

    async def generate(
        self, system_message: str, messages: List[Dict[str, Any]], **kwargs
    ) -> LLMResponse:
        """Generate a response. Pass image_output=True for image generation."""
        if kwargs.get("image_output"):
            return await self._generate_with_image(system_message, messages, **kwargs)
        response = await self._generate_text(system_message, messages, **kwargs)
        if isinstance(response, LLMResponse):
            return response
        return LLMResponse(text=response)

    # ------------------------------------------------------------------
    # Text generation (Chat Completions API)
    # ------------------------------------------------------------------

    async def _generate_text(
        self, system_message: str, messages: List[Dict[str, Any]], **kwargs
    ) -> LLMResponse:
        # None means the caller explicitly requests the original message list
        # without an additional system message (e.g. task-only initialization).
        formatted_messages = [] if system_message is None else [{"role": "system", "content": system_message}]
        formatted_messages.extend(messages)

        is_reasoning = is_openai_reasoning_model(self.model, self.api_base)

        if is_reasoning:
            params = {
                "model": self.model,
                "messages": formatted_messages,
                "max_completion_tokens": kwargs.get("max_tokens", self.max_tokens),
            }
            reasoning_effort = kwargs.get("reasoning_effort", self.reasoning_effort)
            if reasoning_effort is not None:
                params["reasoning_effort"] = reasoning_effort
            if "verbosity" in kwargs:
                params["verbosity"] = kwargs["verbosity"]
        else:
            params = {
                "model": self.model,
                "messages": formatted_messages,
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            }
            temperature = kwargs.get("temperature", self.temperature)
            if temperature is not None and not self.omit_temperature:
                params["temperature"] = temperature
            top_p = kwargs.get("top_p", self.top_p)
            if top_p is not None:
                params["top_p"] = top_p
            reasoning_effort = kwargs.get("reasoning_effort", self.reasoning_effort)
            if reasoning_effort is not None:
                params["reasoning_effort"] = reasoning_effort

        # Provider routing/settings (e.g. OpenRouter): the model's own body, then the request's.
        if "extra_body" in kwargs and not isinstance(kwargs["extra_body"], dict):
            raise ValueError("extra_body must be a mapping")
        body = {**copy.deepcopy(self.extra_body or {}), **copy.deepcopy(kwargs.get("extra_body") or {})}
        if self.reasoning_param == "openrouter" and "reasoning_effort" in params:
            body["reasoning"] = {"effort": params.pop("reasoning_effort")}
        if body or "extra_body" in kwargs:
            params["extra_body"] = body

        # Add response_format if requested (e.g. {"type": "json_object"})
        response_format = kwargs.get("response_format")
        if response_format is not None:
            params["response_format"] = response_format

        # A routed request (OpenRouter with require_parameters) leaves out logprobs=False: it asks for nothing, but would
        # restrict routing to providers that support logprobs.
        if "logprobs" in kwargs and not (self.extra_body and kwargs["logprobs"] is False):
            params["logprobs"] = kwargs["logprobs"]
        if "top_logprobs" in kwargs:
            top_count = kwargs["top_logprobs"]
            if type(top_count) is not int or not 0 <= top_count <= 20:
                raise ValueError("top_logprobs must be an integer between 0 and 20")
            if not params.get("logprobs"):
                raise ValueError("top_logprobs requires logprobs=True")
            params["top_logprobs"] = top_count

        retries, retry_delay, timeout = self._resolve_retry_options(**kwargs)
        # Budgeted calls and scoring own their complete request allowance.
        if kwargs.get("single_request", self.single_request):
            params["_single_request"] = True
        if params.get("logprobs") or params.get("_single_request"):
            retries = 0
        attempt = 0

        while attempt <= retries:
            try:
                return await asyncio.wait_for(self._call_api(params), timeout=timeout)
            except asyncio.TimeoutError:
                if attempt < retries:
                    logger.warning(f"Timeout attempt {attempt + 1}/{retries + 1}, retrying...")
                    attempt += 1
                    await asyncio.sleep(retry_delay)
                else:
                    raise
            except Exception as e:
                if params.get("logprobs") or params.get("_single_request"):
                    raise
                downgrade_action = self._maybe_downgrade_response_format(params, e)
                if downgrade_action is not None:
                    logger.warning(
                        f"response_format downgrade applied ({downgrade_action}) after API error: {e}"
                    )
                    continue
                if attempt < retries:
                    logger.warning(f"Error attempt {attempt + 1}/{retries + 1}: {e}, retrying...")
                    attempt += 1
                    await asyncio.sleep(retry_delay)
                else:
                    raise

    def _error_mentions_response_format(self, error: Exception) -> bool:
        error_text_parts = [str(error)]

        body = getattr(error, "body", None)
        if body is not None:
            error_text_parts.append(str(body))

        response = getattr(error, "response", None)
        if response is not None:
            response_text = getattr(response, "text", None)
            if response_text:
                error_text_parts.append(str(response_text))

        error_text = " ".join(error_text_parts).lower()
        return "response_format" in error_text or "response format" in error_text

    def _maybe_downgrade_response_format(
        self, params: Dict[str, Any], error: Exception
    ) -> Optional[str]:
        if not self._error_mentions_response_format(error):
            return None

        response_format = params.get("response_format")
        if not isinstance(response_format, dict):
            return None

        format_type = response_format.get("type")
        if format_type == "json_schema":
            params["response_format"] = {"type": "json_object"}
            return "json_schema->json_object"

        if format_type == "json_object":
            params.pop("response_format", None)
            return "json_object->none"

        return None

    async def _call_api(self, params: Dict[str, Any]) -> LLMResponse:
        loop = asyncio.get_running_loop()
        params = dict(params)
        single_request = params.pop("_single_request", False)
        try:
            client = (
                self.client.with_options(max_retries=0)
                if params.get("logprobs") or single_request
                else self.client
            )
            response = await loop.run_in_executor(
                None, lambda: client.chat.completions.create(**params)
            )
            choice = response.choices[0]
            return LLMResponse(
                text=choice.message.content or "",
                usage=_extract_usage(response),
                logprobs=_extract_logprobs(choice),
                finish_reason=_field(choice, "finish_reason"),
                response_id=_field(response, "id"),
                model=_field(response, "model"),
                system_fingerprint=_field(response, "system_fingerprint"),
            )
        except (openai.BadRequestError, openai.APIStatusError) as exc:
            if params.get("logprobs") or single_request:
                raise
            # Some Azure deployments only expose the Responses API.
            # Fall back transparently when Chat Completions is unsupported.
            if "unsupported" not in str(exc).lower() and "not found" not in str(exc).lower():
                raise
            logger.info("Chat Completions unsupported; falling back to Responses API")
            return await self._call_api_via_responses(params)

    async def _call_api_via_responses(self, params: Dict[str, Any]) -> LLMResponse:
        """Translate a Chat-Completions-style *params* dict into a Responses API
        call and return the assistant text."""
        messages = params.get("messages", [])
        input_items = self._convert_to_responses_input(
            [m for m in messages if m.get("role") != "system"]
        )
        system_msg = next((m["content"] for m in messages if m.get("role") == "system"), None)
        resp_params: Dict[str, Any] = {
            "model": params.get("model", self.model),
            "input": input_items,
        }
        if system_msg:
            resp_params["instructions"] = system_msg
        if params.get("max_tokens"):
            resp_params["max_output_tokens"] = params["max_tokens"]
        if params.get("max_completion_tokens"):
            resp_params["max_output_tokens"] = params["max_completion_tokens"]
        if params.get("temperature") is not None:
            resp_params["temperature"] = params["temperature"]
        if params.get("reasoning_effort") is not None:
            resp_params["reasoning"] = {"effort": params["reasoning_effort"]}

        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(
            None, lambda: self.client.responses.create(**resp_params)
        )
        text, _ = self._extract_responses_output(response)
        return LLMResponse(text=text or "", usage=_extract_usage(response))

    def _resolve_retry_options(self, **kwargs) -> Tuple[int, int, int]:
        """Resolve retry/timeout options from kwargs, falling back to instance defaults."""
        retries = kwargs.get("retries", self.retries)
        if retries is None:
            retries = 0
        retry_delay = kwargs.get("retry_delay", self.retry_delay)
        if retry_delay is None:
            retry_delay = 2
        timeout = kwargs.get("timeout", self.timeout)
        if timeout is None:
            timeout = 300
        return retries, retry_delay, timeout

    # ------------------------------------------------------------------
    # Image generation (OpenAI Responses API)
    # ------------------------------------------------------------------

    async def _generate_with_image(
        self,
        system_message: str,
        messages: List[Dict[str, Any]],
        **kwargs,
    ) -> LLMResponse:
        output_dir = kwargs.get("output_dir", tempfile.gettempdir())
        program_id = kwargs.get("program_id", "")

        input_items = convert_messages_to_responses_input(messages)

        params: Dict[str, Any] = {
            "model": self.model,
            "input": input_items,
            "tools": [
                {
                    "type": "image_generation",
                    "quality": kwargs.get("image_quality", "medium"),
                    "size": kwargs.get("image_size", "1024x1024"),
                    "output_format": "png",
                }
            ],
        }
        if system_message:
            params["instructions"] = system_message
        is_reasoning = self.model.lower().startswith(REASONING_MODEL_PREFIXES)
        if not is_reasoning and self.temperature is not None:
            params["temperature"] = kwargs.get("temperature", self.temperature)
        if self.max_tokens is not None:
            params["max_output_tokens"] = kwargs.get("max_tokens", self.max_tokens)

        retries, retry_delay, timeout = self._resolve_retry_options(**kwargs)

        for attempt in range(retries + 1):
            try:
                response = await asyncio.wait_for(self._call_responses_api(params), timeout=timeout)
                text, image_b64, _ = extract_responses_output(response)

                image_path = None
                if image_b64:
                    os.makedirs(output_dir, exist_ok=True)
                    fname = f"{program_id or _uuid.uuid4().hex[:12]}.png"
                    image_path = os.path.join(output_dir, fname)
                    with open(image_path, "wb") as f:
                        f.write(base64.b64decode(image_b64))
                    logger.info(f"Image saved: {image_path}")

                return LLMResponse(
                    text=text,
                    image_path=image_path,
                    usage=_extract_usage(response),
                )

            except asyncio.TimeoutError:
                if attempt < retries:
                    logger.warning(
                        f"Image timeout attempt {attempt + 1}/{retries + 1}, retrying..."
                    )
                    await asyncio.sleep(retry_delay)
                else:
                    raise
            except Exception as e:
                if attempt < retries:
                    logger.warning(
                        f"Image error attempt {attempt + 1}/{retries + 1}: {e}, retrying..."
                    )
                    await asyncio.sleep(retry_delay)
                else:
                    raise

    async def _call_responses_api(self, params: Dict[str, Any]):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, lambda: self.client.responses.create(**params))
