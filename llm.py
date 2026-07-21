"""
The one primitive everything else is built on.

Every agent node in this system is, underneath, a single call to call_llm().
If you understand this file, you understand the mechanical core of the project.

We use SYNCHRONOUS code on purpose -- easier to read and debug, and this system
does not need concurrency yet.

PROVIDER NOTE: we use Groq, which speaks the OpenAI-compatible dialect. That
shape differs from Anthropic's in two ways, both sealed inside call_llm():
  1. the system prompt goes INSIDE the messages list as a "system" role
  2. the reply text lives at response.choices[0].message.content
Swapping providers touches this file and config.py, and nothing else.
"""

import json
import re

from groq import Groq

import config

client = Groq(api_key=config.GROQ_API_KEY)


def call_llm(system_prompt: str, user_message: str, model: str) -> str:
    """Send one message to the model, return the raw text of the reply."""
    response = client.chat.completions.create(
        model=model,
        max_tokens=config.MAX_TOKENS,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content


def extract_json(text: str) -> dict:
    """
    Turn the model's text reply into a Python dict.

    LLMs sometimes wrap JSON in prose or ```json fences -- and sometimes return
    something that isn't JSON at all (an empty string, a refusal, a hiccup).
    This function digs out the JSON if it's there, and raises a CLEAR error if it
    genuinely isn't -- so callers can handle that case instead of getting a
    cryptic crash deep inside json.loads.
    """
    if text is None or text.strip() == "":
        raise ValueError("The model returned an empty response (no JSON to parse).")

    # 1. Prefer JSON inside a ```json ... ``` fence.
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        candidate = fenced.group(1)
    else:
        # 2. Otherwise grab the first {...} block.
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        candidate = brace.group(0) if brace else None

    if candidate is None:
        # 3. No JSON found at all -- fail with a message that shows what we got.
        preview = text[:200].replace("\n", " ")
        raise ValueError(
            f"No JSON object found in the model's reply. "
            f"The model said (first 200 chars): {preview!r}"
        )

    return json.loads(candidate)
