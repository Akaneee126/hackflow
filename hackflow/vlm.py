"""Cloud VLM call through the Anthropic Messages API (works with a relay via base_url)."""
from __future__ import annotations

import base64
import os

import anthropic

DEFAULT_MODEL = "claude-sonnet-5"


def make_vlm(model: str | None = None):
    """Env: HACKFLOW_API_KEY (falls back to ANTHROPIC_AUTH_TOKEN / ANTHROPIC_API_KEY),
    HACKFLOW_BASE_URL (falls back to ANTHROPIC_BASE_URL), HACKFLOW_MODEL."""
    key = os.environ.get("HACKFLOW_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") \
        or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("set HACKFLOW_API_KEY (or ANTHROPIC_AUTH_TOKEN)")
    client = anthropic.Anthropic(
        auth_token=key,
        base_url=os.environ.get("HACKFLOW_BASE_URL") or os.environ.get("ANTHROPIC_BASE_URL"),
        timeout=30.0,
    )
    model = model or os.environ.get("HACKFLOW_MODEL", DEFAULT_MODEL)

    def call(system: str, user: str, jpeg: bytes) -> str:
        msg = client.messages.create(
            model=model,
            max_tokens=500,
            system=system,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": base64.b64encode(jpeg).decode()}},
                {"type": "text", "text": user},
            ]}],
        )
        return "".join(b.text for b in msg.content if b.type == "text")

    return call
