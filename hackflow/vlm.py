"""OpenAI-compatible Chat Completions vision call."""
from __future__ import annotations

import base64
import os

from openai import OpenAI

# Balanced multimodal model suited to interactive vision and planning.
DEFAULT_MODEL = "gpt-6.3-astra"


def make_vlm(model: str | None = None):
    """Read an OpenAI API key from HACKFLOW_API_KEY or OPENAI_API_KEY.

    ChatGPT/Codex subscription credentials are not OpenAI API credentials.
    Configure a separate API key from the OpenAI Platform.
    """
    key = os.environ.get("HACKFLOW_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("请设置 OpenAI Platform API key（HACKFLOW_API_KEY 或 OPENAI_API_KEY）")
    client = OpenAI(api_key=key, base_url=os.environ.get("HACKFLOW_BASE_URL"),
                    timeout=30.0, max_retries=0)
    model = model or os.environ.get("HACKFLOW_MODEL", DEFAULT_MODEL)

    def call(system: str, user: str, jpeg: bytes | None) -> str:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "text", "text": user},
                    {"type": "image_url", "image_url": {
                        "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
                ] if jpeg else user},
            ],
            max_tokens=500,
        )
        return response.choices[0].message.content or ""

    return call
