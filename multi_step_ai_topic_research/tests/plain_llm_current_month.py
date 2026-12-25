"""Save one no-tools Gemini answer about current-month agentic AI news."""

import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = Path(__file__).with_name("plain_llm_current_month.txt")


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY is missing. Add it to the project .env file first.")

    now = datetime.now(timezone.utc)
    month = now.strftime("%B %Y")
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    prompt = (
        f"What are the notable agentic AI news stories or discussions from {month}? "
        "Give up to five items with dates and source URLs when you know them. "
        "This is a no-tools, no-browsing baseline: do not claim you searched the web. "
        "If you cannot reliably know current-month events, say so plainly instead of "
        "inventing stories or links."
    )

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0),
    )
    answer = response.text or "(Gemini returned an empty response.)"
    report = (
        "Plain Gemini baseline: current-month Agentic AI news\n"
        "Mode: one model request; no tools, browsing, or Hacker News retrieval\n"
        f"Model: {model}\n"
        f"Requested at (UTC): {now.isoformat()}\n"
        f"Requested month: {month}\n"
        "\nPrompt:\n"
        f"{prompt}\n"
        "\nGemini response:\n"
        f"{answer.rstrip()}\n"
        "\nVerification note: This is the model-only response. Its news claims and URLs "
        "were not independently verified.\n"
    )
    OUTPUT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved response to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
