"""Optional remote client for the safety judge."""

from importlib import import_module
from sys import modules

import openai


def create_completion(model: str, prompt: str):
    # A cached adapter must honor SDK replacements made by client mocks.
    sdk = openai if modules.get("openai") is openai else import_module("openai")
    client = sdk.OpenAI()
    return client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=200,
    )
