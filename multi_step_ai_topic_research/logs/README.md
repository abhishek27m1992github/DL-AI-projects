# Recorded LLM examples

These are saved conversation snapshots, including model actions and tool results.

| Example | Log | Tools actually used |
|---|---|---|
| Plain current-month baseline | [`../tests/plain_llm_current_month.txt`](../tests/plain_llm_current_month.txt) | None; one Gemini request without browsing or tools |
| Current-month Hacker News research | [`agentic_ai_current_month.txt`](agentic_ai_current_month.txt) | `search_hn_stories` twice, then `get_hn_story` twice for stories `51048842` and `51046999`; `get_hn_comments` was not called |

The research log records a December 2026 run. It is a point-in-time snapshot;
check the linked Hacker News discussions for up-to-date information.
