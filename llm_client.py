from dataclasses import dataclass
from typing import Any

from openai import OpenAI

import config
from api_loader import load_api_registry


@dataclass(frozen=True, slots=True)
class LLMConfig:
    alias: str
    api_site: str
    api_model: str
    protocol: str


@dataclass(frozen=True, slots=True)
class LLMResponse:
    id: str
    model: str
    text: str
    finish_reason: str | None
    usage: dict[str, int] | None


class LLMClient:
    def __init__(self, model_alias: str):
        endpoint = load_api_registry(config.API_KEY_FILE).resolve(model_alias).require_credentials()
        self.config = LLMConfig(
            endpoint.alias, endpoint.api_site, endpoint.api_model, endpoint.protocol,
        )
        self.client = OpenAI(
            base_url=endpoint.base_url,
            api_key=endpoint.api_key,
            timeout=config.REQUEST_TIMEOUT_SECONDS,
            max_retries=config.MAX_RETRIES,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 200000,
        response_format: dict[str, str] | None = None,
    ) -> LLMResponse:
        if self.config.protocol == "responses":
            options: dict[str, Any] = {
                "model": self.config.api_model,
                "input": messages,
                "temperature": temperature,
                "max_output_tokens": max_tokens,
                "store": False,
            }
            if response_format is not None:
                options["text"] = {"format": response_format}
            response = self.client.responses.create(**options)
            usage = None if response.usage is None else {
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.total_tokens,
            }
            return LLMResponse(
                response.id, response.model, response.output_text,
                response.status, usage,
            )

        options: dict[str, Any] = {
            "model": self.config.api_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            options["response_format"] = response_format
        response = self.client.chat.completions.create(**options)
        choice = response.choices[0]
        usage = None if response.usage is None else {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }
        return LLMResponse(
            response.id, response.model, choice.message.content or "",
            choice.finish_reason, usage,
        )
