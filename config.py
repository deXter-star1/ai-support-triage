"""
Central configuration. Everything you might want to change lives here,
so you never hunt through the codebase to swap a model or a constant.
"""

import os

# Your Groq API key is read from the environment, never hardcoded.
# On your machine:  export GROQ_API_KEY="gsk_..."
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

# Which model each node uses.
# Cheap/fast model for simple extraction, stronger model for judgment and writing.
#
# Groq retires models on a schedule. As of mid-2026 the old Llama chat IDs
# (llama-3.1-8b-instant, llama-3.3-70b-versatile) are being deprecated, and Groq
# recommends the GPT-OSS models below. The live list is always at
# https://console.groq.com/docs/models -- if a call returns a
# "model not found / decommissioned" error, THIS is the line to change.
MODEL_CLASSIFIER = "openai/gpt-oss-20b"    # extraction: cheap + very fast is fine
MODEL_JUDGE      = "openai/gpt-oss-120b"   # a real decision: use the stronger model
MODEL_DRAFTER    = "openai/gpt-oss-120b"   # writing quality matters here
MODEL_QA         = "openai/gpt-oss-120b"   # careful checking

# Max tokens any single call may return.
MAX_TOKENS = 1024
