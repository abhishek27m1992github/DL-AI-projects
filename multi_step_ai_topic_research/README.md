# Multi-step AI topic research

A small Gemini research agent that discovers current-month agentic AI discussions on Hacker News. It uses real Hacker News search results and the official Hacker News item API instead of relying on model memory.

## Setup

Requires Python 3.9 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY` to your own key. Do not commit `.env`.

## Run

From this directory:

```bash
python agent.py
```

Or give the agent a specific search request:

```bash
python agent.py "Find current-month Hacker News discussions about agentic coding agents"
```

The default request researches notable agentic AI topics for the current UTC calendar month. The script prints the full observable interaction history on each model call, including each model action, tool call, and tool result. It does not expose private chain-of-thought.

## Custom research tools

The agent exposes three named tools with argument schemas declared in `agent.py`:

| Tool | Purpose | Data source |
|---|---|---|
| `search_hn_stories(query, year?, month?)` | Search stories in a calendar-month window; defaults to the current month | Hacker News Search API (`hn.algolia.com`, the search service used for Hacker News) |
| `get_hn_story(story_id)` | Verify story title, author, date, score, and source link | Official Hacker News Firebase API |
| `get_hn_comments(story_id, limit?)` | Read a bounded sample of top-level discussion comments | Official Hacker News Firebase API |

Tool arguments are checked and tool/network errors are returned to Gemini with actionable messages. The loop includes the complete history in every model query and requires two successful tool calls before accepting a final answer.

## Notes

- Search results are limited to Hacker News stories within the selected month; the default is the current month.
- The final summary should cite the Hacker News discussion links returned by the tools.
- The agent makes external requests to Google Gemini and public Hacker News services. Do not put private information in the research prompt.

## Model-only baseline

Use this two-run check to compare Gemini's answer without tools against the
tool-enabled research agent. Use the same topic and month for both runs.

1. Make one plain Gemini request, with no search tools or browsing:

```bash
python tests/plain_llm_current_month.py
```

The exact prompt and response are saved to
[`tests/plain_llm_current_month.txt`](tests/plain_llm_current_month.txt). Open or
copy this file to keep the no-tools baseline for comparison. The recorded
December 2026 run says Gemini cannot reliably report news after its January 2025
knowledge cutoff; a later run may produce a different response.

2. Ask the same question using the research tools:

```bash
python agent.py "Find agentic AI discussions from the current UTC month on Hacker News. Use the research tools and include the story links."
```

3. Check the terminal trace and compare it with the saved baseline. Confirm the
search results and story details are from the current month, then open the
returned Hacker News links to verify the topics. The trace displays each tool
call and result. This comparison is manual: it shows what changed when tools
were available, but does not automatically prove every model summary is true.

See [`logs/README.md`](logs/README.md) for the saved example logs and the tools
actually used in the recorded run.
