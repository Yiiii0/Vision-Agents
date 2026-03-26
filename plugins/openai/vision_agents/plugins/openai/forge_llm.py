import os
from typing import Optional

from openai import AsyncOpenAI

from .chat_completions.chat_completions_llm import ChatCompletionsLLM


class ForgeLLM(ChatCompletionsLLM):
    """Forge LLM wrapper built on OpenAI-compatible Chat Completions."""

    def __init__(
        self,
        model: str = "OpenAI/gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        client: Optional[AsyncOpenAI] = None,
    ) -> None:
        """Initialize Forge LLM client.

        Args:
            model: Forge model in Provider/model-name format.
            api_key: Forge API key. Defaults to FORGE_API_KEY env var.
            base_url: Optional Forge base URL. Defaults to FORGE_API_BASE env var
                or Forge public endpoint.
            client: Optional preconfigured AsyncOpenAI client.
        """
        resolved_api_key = api_key or os.environ.get("FORGE_API_KEY")
        resolved_base_url = (
            base_url
            or os.environ.get("FORGE_API_BASE")
            or "https://api.forge.tensorblock.co/v1"
        )
        super().__init__(
            model=model,
            api_key=resolved_api_key,
            base_url=resolved_base_url,
            client=client,
        )
