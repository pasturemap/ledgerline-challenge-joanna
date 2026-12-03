"""
Check that your AI key works before the clock starts.

Usage:
    python scripts/test_ai.py
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

key = os.getenv("ANTHROPIC_API_KEY", "").strip()
model = os.getenv("MODEL", "claude-haiku-5-5").strip()
if not key:
    sys.exit("ANTHROPIC_API_KEY is missing from .env")

import anthropic  # noqa: E402

client = anthropic.Anthropic(api_key=key)
reply = client.messages.create(
    model=model,
    max_tokens=20,
    messages=[{"role": "user", "content": "Reply with the single word OK."}],
)
print(f"Model: {model}")
print(f"Reply: {reply.content[0].text.strip()}")
print("Your AI key works.")
