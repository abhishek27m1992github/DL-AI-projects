"""Research current-month agentic AI discussions on Hacker News."""

#   LLM decides -> tool executes -> result feeds back -> LLM decides again
# Setup (once):  pip install google-genai python-dotenv
# Put your key in a file named .env next to this script:  GEMINI_API_KEY=your-key-here


import calendar
import html
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types


load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
HN_SEARCH_URL = "https://hn.algolia.com/api/v1/search_by_date"
HN_ITEM_URL = "https://hacker-news.firebaseio.com/v0/item/{item_id}.json"
MAX_TOOL_CALLS_BEFORE_FINAL = 2
MAX_COMMENTS = 10
client = None


TOOL_SCHEMAS = [
    {
        "name": "search_hn_stories",
        "description": (
            "Search Hacker News stories for agentic AI topics in a specified month. "
            "Defaults to the current month. Returns story IDs, dates, scores, links, "
            "and short text snippets. Use this first to discover recent topics."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Specific Hacker News search terms."},
                "year": {"type": "integer", "description": "Calendar year; defaults to the current year."},
                "month": {"type": "integer", "description": "Month from 1 to 12; defaults to the current month."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_hn_story",
        "description": (
            "Fetch a Hacker News story by its numeric ID from the official HN API. "
            "Use IDs returned by search_hn_stories to verify a candidate story."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "story_id": {"type": "integer", "description": "Numeric Hacker News story ID."},
            },
            "required": ["story_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_hn_comments",
        "description": (
            "Fetch a small sample of top-level comments for a Hacker News story. "
            "Use this to check community discussion before summarizing a topic."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "story_id": {"type": "integer", "description": "Numeric Hacker News story ID."},
                "limit": {
                    "type": "integer",
                    "description": "Maximum comments to retrieve (1 to 10; defaults to 5).",
                },
            },
            "required": ["story_id"],
            "additionalProperties": False,
        },
    },
]

TOOL_NAMES = {schema["name"] for schema in TOOL_SCHEMAS}

SYSTEM_PROMPT = f"""You are a research agent that finds current-month agentic AI topics
discussed on Hacker News. Use only evidence returned by the tools; do not invent
stories, dates, scores, quotes, or URLs.

Available tools and argument schemas:
{json.dumps(TOOL_SCHEMAS, indent=2)}

Return exactly one JSON object per turn:
- To call a tool: {{"tool_name":"search_hn_stories","tool_arguments":{{"query":"agentic AI"}}}}
- To finish: {{"answer":"Your concise findings with dates and source links."}}

Research rules:
- Search the current calendar month unless the user specifies another month.
- Make at least two successful tool calls before the final answer. Search first,
  then verify a story and inspect its comments or search again.
- Keep each tool call focused. Base topic summaries on the returned story text
  and discussion, and clearly distinguish evidence from your summary.
- Include Hacker News links for every reported story. If the search returns no
  results, say so rather than using older stories.
- Output JSON only. Do not output private chain-of-thought; the application shows
  the observable queries, model actions, tool calls, and tool results.
"""


def fetch_json(url: str) -> object:
    """Fetch JSON from a public Hacker News endpoint with bounded timeout."""
    request = Request(url, headers={"User-Agent": "MultiStepAITopicResearch/1.0"})
    try:
        with urlopen(request, timeout=15) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Hacker News returned HTTP {exc.code} for this request.") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not connect to Hacker News: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError("Hacker News request timed out; try again.") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Hacker News returned data that was not valid JSON.") from exc


def current_month() -> tuple[int, int]:
    now = datetime.now(timezone.utc)
    return now.year, now.month


def month_bounds(year: int, month: int) -> tuple[int, int]:
    """Return Unix timestamps for the start and end of the requested month."""
    if not 2007 <= year <= datetime.now(timezone.utc).year:
        raise ValueError("year must be between 2007 and the current year.")
    if not 1 <= month <= 12:
        raise ValueError("month must be from 1 to 12.")
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    if month == 12:
        end = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        end = datetime(year, month + 1, 1, tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    if start > now:
        raise ValueError("The requested month has not started yet.")
    end = min(end, now)
    return calendar.timegm(start.utctimetuple()), calendar.timegm(end.utctimetuple())


def search_hn_stories(query: str, year: Optional[int] = None, month: Optional[int] = None) -> dict:
    """Search Hacker News' search index, limited to a calendar-month window."""
    query = query.strip() if isinstance(query, str) else ""
    if not query:
        raise ValueError("query must contain search terms, such as 'agentic AI'.")
    if len(query) > 120:
        raise ValueError("query must be 120 characters or fewer.")
    current_year, current_month_number = current_month()
    year = current_year if year is None else int(year)
    month = current_month_number if month is None else int(month)
    start, end = month_bounds(year, month)
    params = urlencode({
        "query": query,
        "tags": "story",
        "numericFilters": f"created_at_i>={start},created_at_i<{end}",
        "hitsPerPage": 10,
    })
    payload = fetch_json(f"{HN_SEARCH_URL}?{params}")
    if not isinstance(payload, dict) or not isinstance(payload.get("hits"), list):
        raise RuntimeError("Hacker News search returned an unexpected response.")

    stories = []
    for hit in payload["hits"]:
        if not isinstance(hit, dict):
            continue
        story_id = hit.get("objectID")
        title = hit.get("title") or hit.get("story_title")
        if not story_id or not title:
            continue
        stories.append({
            "story_id": int(story_id),
            "title": html.unescape(str(title)),
            "created_at": hit.get("created_at"),
            "points": hit.get("points"),
            "comments": hit.get("num_comments"),
            "url": hit.get("url"),
            "hn_url": f"https://news.ycombinator.com/item?id={story_id}",
            "snippet": html.unescape(str(hit.get("story_text") or ""))[:500],
        })
    return {
        "query": query,
        "month": f"{year:04d}-{month:02d}",
        "result_count": len(stories),
        "stories": stories,
    }


def validate_story_id(story_id: int) -> int:
    try:
        value = int(story_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("story_id must be a numeric Hacker News story ID.") from exc
    if value <= 0:
        raise ValueError("story_id must be a positive Hacker News story ID.")
    return value


def get_hn_story(story_id: int) -> dict:
    """Retrieve a story from the official Hacker News Firebase API."""
    item_id = validate_story_id(story_id)
    item = fetch_json(HN_ITEM_URL.format(item_id=item_id))
    if not isinstance(item, dict) or item.get("type") != "story":
        raise ValueError(f"Hacker News story {item_id} was not found or is no longer available.")
    return {
        "story_id": item_id,
        "title": html.unescape(str(item.get("title") or "")),
        "by": item.get("by"),
        "time": item.get("time"),
        "score": item.get("score"),
        "comments": item.get("descendants", 0),
        "url": item.get("url"),
        "hn_url": f"https://news.ycombinator.com/item?id={item_id}",
        "text": html.unescape(str(item.get("text") or ""))[:1200],
    }


def get_hn_comments(story_id: int, limit: int = 5) -> dict:
    """Fetch a bounded sample of top-level comments from the official HN API."""
    item_id = validate_story_id(story_id)
    try:
        limit = int(limit)
    except (TypeError, ValueError) as exc:
        raise ValueError("limit must be a whole number from 1 to 10.") from exc
    if not 1 <= limit <= MAX_COMMENTS:
        raise ValueError(f"limit must be from 1 to {MAX_COMMENTS}.")

    story = fetch_json(HN_ITEM_URL.format(item_id=item_id))
    if not isinstance(story, dict) or story.get("type") != "story":
        raise ValueError(f"Hacker News story {item_id} was not found or is no longer available.")
    comments = []
    for comment_id in (story.get("kids") or [])[:limit]:
        comment = fetch_json(HN_ITEM_URL.format(item_id=comment_id))
        if not isinstance(comment, dict) or comment.get("deleted") or comment.get("dead"):
            continue
        text = html.unescape(str(comment.get("text") or ""))
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            comments.append({"comment_id": comment_id, "by": comment.get("by"), "text": text[:700]})
    return {"story_id": item_id, "hn_url": f"https://news.ycombinator.com/item?id={item_id}", "comments": comments}


TOOLS = {
    "search_hn_stories": search_hn_stories,
    "get_hn_story": get_hn_story,
    "get_hn_comments": get_hn_comments,
}


def get_client():
    """Create the Gemini client only when a model request is needed."""
    global client
    if client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is missing. Add it to the .env file and run again.")
        client = genai.Client(api_key=api_key)
    return client


def render_history(messages: list[dict[str, str]]) -> str:
    """Serialize every prior user, model, and tool event into the next query."""
    labels = {"user": "User query", "assistant": "LLM response", "tool": "Tool result"}
    return "\n\n".join(f"{labels[msg['role']]}:\n{msg['content']}" for msg in messages)


def call_llm(messages: list[dict[str, str]]) -> str:
    """Call Gemini once; retry only transient rate-limit failures."""
    prompt = render_history(messages)
    for attempt in range(4):
        try:
            response = get_client().models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0,
                    response_mime_type="application/json",
                ),
            )
            if not response.text:
                raise RuntimeError("Gemini returned an empty response.")
            return response.text
        except errors.ClientError as exc:
            if exc.code != 429 or attempt == 3:
                raise
            match = re.search(r"retry in ([\d.]+)s", str(exc), re.IGNORECASE)
            wait = float(match.group(1)) + 1 if match else 30
            print(f"Rate limited; retrying the same model query in {wait:.0f} seconds.")
            time.sleep(wait)
    raise RuntimeError("Gemini request failed after rate-limit retries.")


def parse_llm_response(text: str) -> dict:
    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Gemini response was not valid JSON: {exc.msg}") from exc
    if not isinstance(result, dict):
        raise ValueError("Gemini response must be a JSON object.")
    if "answer" in result and isinstance(result["answer"], str) and result["answer"].strip():
        return result
    if result.get("tool_name") in TOOL_NAMES and isinstance(result.get("tool_arguments", {}), dict):
        return result
    raise ValueError("Expected an answer string or a known tool name with object arguments.")


def execute_tool(tool_name: str, arguments: dict) -> dict:
    """Run one named research tool and return actionable errors as tool data."""
    if tool_name not in TOOLS:
        return {"error": f"Unknown tool '{tool_name}'. Choose one of: {', '.join(TOOLS)}."}
    try:
        return TOOLS[tool_name](**arguments)
    except TypeError as exc:
        schema = next(schema for schema in TOOL_SCHEMAS if schema["name"] == tool_name)
        required = ", ".join(schema["parameters"].get("required", [])) or "no required arguments"
        return {"error": f"Invalid arguments for {tool_name}: {exc}. Required: {required}."}
    except (ValueError, RuntimeError) as exc:
        return {"error": str(exc)}


def run_agent(
    user_query: str = (
        "Find the newest notable agentic AI topics discussed on Hacker News this month. "
        "Research a few stories and their comments, then summarize them with links."
    ),
    max_iterations: int = 8,
) -> Optional[str]:
    """Run a multi-turn tool loop while printing the complete observable trace."""
    print("=" * 72)
    print(f"Research request: {user_query}")
    print("Trace shows queries, model actions, tool calls, and tool results (not private reasoning).")
    messages = [{"role": "user", "content": user_query}]
    successful_tool_calls = 0

    for iteration in range(1, max_iterations + 1):
        print(f"\n{'=' * 20} LLM request {iteration}: full history {'=' * 20}")
        print(render_history(messages))
        response_text = call_llm(messages)
        print(f"\nLLM response {iteration}:\n{response_text}")

        try:
            parsed = parse_llm_response(response_text)
        except ValueError as exc:
            messages.extend([
                {"role": "assistant", "content": response_text},
                {"role": "user", "content": f"Protocol error: {exc} Return one valid JSON object."},
            ])
            continue

        if "answer" in parsed:
            if successful_tool_calls < MAX_TOOL_CALLS_BEFORE_FINAL:
                messages.extend([
                    {"role": "assistant", "content": response_text},
                    {
                        "role": "user",
                        "content": (
                            "Continue the research before finishing. Make another useful Hacker News "
                            f"tool call; at least {MAX_TOOL_CALLS_BEFORE_FINAL} successful tool calls are required."
                        ),
                    },
                ])
                continue
            print(f"\n{'=' * 24} Final result {'=' * 24}\n{parsed['answer']}")
            return parsed["answer"]

        tool_name = parsed["tool_name"]
        arguments = parsed.get("tool_arguments", {})
        print(f"\nTool call: {tool_name}({json.dumps(arguments, ensure_ascii=False)})")
        result = execute_tool(tool_name, arguments)
        if "error" not in result:
            successful_tool_calls += 1
        result_text = json.dumps(result, ensure_ascii=False)
        print(f"Tool result ({tool_name}):\n{result_text}")
        messages.extend([
            {"role": "assistant", "content": response_text},
            {"role": "tool", "content": f"{tool_name}: {result_text}"},
        ])

    print(f"\nStopped after {max_iterations} model calls without a final answer.")
    return None


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]).strip()
    try:
        answer = run_agent(query) if query else run_agent()
        if answer is None:
            sys.exit(1)
    except (RuntimeError, errors.ClientError) as exc:
        print(f"Agent error: {exc}", file=sys.stderr)
        sys.exit(1)
