"""
The one primitive everything else is built on. call_llm() + extract_json().

SYNCHRONOUS. PROVIDER: Groq (OpenAI dialect), sealed here.

Two kinds of resilience live here, both learned from real failures:
  1. RATE LIMITS  -- free tiers cap tokens/minute; on a 429 we wait and retry
                     (exponential backoff) instead of crashing.
  2. BAD JSON     -- models occasionally return slightly-malformed JSON. The
                     node layer handles that by retrying the call; this file
                     just makes the failure a clean, catchable error.
"""

import json
import re
import time

from groq import Groq, RateLimitError

import config

client = Groq(api_key=config.GROQ_API_KEY)

MAX_RETRIES = 6
BASE_WAIT = 2.0


def call_llm(system_prompt: str, user_message: str, model: str) -> str:
    """Send one message; retry with backoff on rate limits."""
    wait = BASE_WAIT
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                max_tokens=config.MAX_TOKENS,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
            )
            return response.choices[0].message.content
        except RateLimitError:
            if attempt == MAX_RETRIES:
                raise
            print(f"    [rate limit hit -- waiting {wait:.0f}s, retry {attempt}/{MAX_RETRIES-1}]")
            time.sleep(wait)
            wait *= 2


def extract_json(text: str) -> dict:
    """
    Turn a model reply into a dict. Raises ValueError (a clean, catchable error)
    if the reply is empty OR contains no parseable JSON. Callers can catch this
    and retry, rather than crashing on one bad generation.
    """
    if text is None or text.strip() == "":
        raise ValueError("The model returned an empty response (no JSON to parse).")

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        candidate = fenced.group(1)
    else:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        candidate = brace.group(0) if brace else None

    if candidate is None:
        preview = text[:200].replace("\n", " ")
        raise ValueError(f"No JSON object found. Model said: {preview!r}")

    try:
        return json.loads(candidate)
    except json.JSONDecodeError as e:
        # Malformed-but-present JSON -> raise a clean error the caller can retry on.
        preview = candidate[:200].replace("\n", " ")
        raise ValueError(f"Malformed JSON in reply ({e}). Got: {preview!r}")


def call_llm_json(system_prompt: str, user_message: str, model: str, retries: int = 2) -> dict:
    """
    Call the model AND parse JSON, retrying the whole call if the JSON comes back
    malformed. A fresh generation almost always parses cleanly. This is what nodes
    that need structured output should use.
    """
    last_err = None
    for attempt in range(retries + 1):
        raw = call_llm(system_prompt, user_message, model)
        try:
            return extract_json(raw)
        except ValueError as e:
            last_err = e
            if attempt < retries:
                print(f"    [bad JSON -- regenerating, attempt {attempt + 1}/{retries}]")
                time.sleep(0.5)
    # Exhausted retries.
    raise last_err
