# /rag/llm.py
from __future__ import annotations
import os
from typing import Optional, List, Dict
from openai import OpenAI

class LLMClient:
    """
    Thin wrapper around chat endpoints.
    Works with:
      - OpenAI    (base_url https://api.openai.com/v1, key OPENAI_API_KEY)
      - DeepSeek  (base_url https://api.deepseek.com/v1, key DEEPSEEK_API_KEY)
      - Anthropic (key ANTHROPIC_API_KEY)
    """

    def __init__(self,
                 provider: str = "openai",
                 model: Optional[str] = None,
                 api_key: Optional[str] = None,
                 base_url: Optional[str] = None,
                 default_temperature: float = 0.2,
                 timeout: int = 120):
        prov = provider.lower()

        if prov == "openai":
            api_key = api_key or os.getenv("OPENAI_API_KEY", "")
            base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
            model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
            self.use_anthropic = False
        elif prov == "deepseek":
            api_key = api_key or os.getenv("DEEPSEEK_API_KEY", "")
            base_url = base_url or os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1")
            model = model or os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
            self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
            self.use_anthropic = False
        elif prov == "anthropic":
            api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
            model = model or os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
            try:
                from anthropic import Anthropic
                self.client = Anthropic(api_key=api_key, timeout=timeout)
                self.use_anthropic = True
            except ImportError:
                raise RuntimeError("anthropic package not installed. Run: pip install anthropic")
        else:
            raise ValueError(f"Unknown provider: {provider}")

        if not api_key:
            raise RuntimeError(f"{provider} API key missing.")

        self.provider = prov
        self.model = model
        self.temperature = default_temperature

    def chat(self, prompt: str, temperature: Optional[float] = None, max_tokens: int = 800):
        t = self.temperature if temperature is None else temperature

        if self.use_anthropic:
            # Anthropic API
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=t,
                messages=[{"role": "user", "content": prompt}]
            )
            return resp.content[0].text
        else:
            # OpenAI-compatible API
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=t,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content
