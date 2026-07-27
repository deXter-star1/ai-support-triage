"""
Central configuration. Everything you might want to change lives here,
so you never hunt through the codebase to swap a model or a constant.
"""

import os

from dotenv import load_dotenv

# Load variables from a local .env file into the environment.
# This runs once, when config is first imported. After this, os.environ.get
# sees anything you put in .env -- so you set your key ONCE in that file
# instead of re-typing `export` in every new terminal.
load_dotenv()

# Your Groq API key. Now read from .env (which is git-ignored and never
# committed). If you prefer, a real `export GROQ_API_KEY=...` still works too --
# load_dotenv does not overwrite a variable that's already set.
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
