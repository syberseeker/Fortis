"""
Condenses multi-turn chat history into a standalone retrieval query.

Only follow-up messages are condensed: a self-contained question is used as
the retrieval query unchanged, so a topic switch is not polluted by the
previous turn. For follow-ups, the standard tier uses a free heuristic (the
last user turn prepended to the new message); the full tier spends a single
LLM call rewriting the question and falls back to the heuristic on any
failure.
"""
import re

# Words that usually point back at an earlier turn. "this"/"that" are left
# out on purpose: "review this config" refers to the uploaded document, and
# "ensure that ..." is a conjunction.
_ANAPHORA = frozenset({
    "it", "its", "they", "them", "their", "theirs", "those", "these",
    "above", "previous", "earlier", "same", "instead", "else", "former", "latter",
})
_FOLLOWUP_PREFIXES = (
    "and ", "but ", "so ", "then ", "also ", "what about", "how about",
    "what if", "why ", "how so", "ok ", "okay ", "more ", "tell me more",
    "go on", "continue", "elaborate", "explain more",
)
_SHORT_MESSAGE_WORDS = 4


def looks_like_followup(message: str) -> bool:
    """Heuristic: does `message` depend on earlier turns to be understood?
    True for very short messages, messages opening like a continuation
    ("and ...", "what about ..."), and messages with back-referring words."""
    words = re.findall(r"[a-z0-9']+", (message or "").lower())
    if not words:
        return False
    if len(words) <= _SHORT_MESSAGE_WORDS:
        return True
    text = " ".join(words) + " "
    if text.startswith(_FOLLOWUP_PREFIXES):
        return True
    return any(word in _ANAPHORA for word in words)


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _has_user_turn(history: list) -> bool:
    return any(
        isinstance(entry, dict) and entry.get("role") == "user"
        for entry in (history or [])
    )


def heuristic_condense(history: list, message: str) -> str:
    """Standalone query = last user turn prepended to the new message, for
    follow-ups only; a self-contained message is returned unchanged."""
    if not looks_like_followup(message):
        return message
    last_user_content = ""
    for entry in reversed(history or []):
        if isinstance(entry, dict) and entry.get("role") == "user":
            last_user_content = _collapse(str(entry.get("content", "")))
            break
    if not last_user_content:
        return message
    if len(last_user_content) > 200:
        last_user_content = last_user_content[:200] + "..."
    return f"{last_user_content} {message}"


def _transcript(history: list) -> str:
    lines = []
    for entry in (history or [])[-6:]:
        role = "User" if entry.get("role") == "user" else "Assistant"
        content = _collapse(str(entry.get("content", "")))[:300]
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _strip_quotes(text: str) -> str:
    text = text.strip()
    while len(text) >= 2 and text[0] in "\"'" and text[-1] == text[0]:
        text = text[1:-1].strip()
    return text


CONDENSE_SYSTEM_PROMPT = (
    "You rewrite a follow-up question as a standalone search query. "
    "Rewrite the latest question as a single standalone search query that "
    "includes any necessary context from the conversation. "
    "Reply with the query text ONLY: no quotes, no explanation, under 80 words."
)


async def condense_query(history: list, message: str, level: str = "standard") -> str:
    """Full tier: one LLM rewrite with graceful fallback to the heuristic.
    Self-contained messages skip the LLM call entirely."""
    if level != "full" or not _has_user_turn(history) or not looks_like_followup(message):
        return heuristic_condense(history, message)
    try:
        from engine import chat

        reply = await chat(
            [
                {"role": "system", "content": CONDENSE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": _transcript(history) + "\n\nLatest question: " + message,
                },
            ],
            temperature=0.0,
            max_tokens=160,
        )
        query = _strip_quotes(reply or "")
        if not query or len(query) > 600:
            raise ValueError("condense reply was empty or oversized")
        return query
    except Exception:
        import logging

        logging.getLogger(__name__).warning(
            "Query condensation failed; using heuristic fallback", exc_info=True
        )
        return heuristic_condense(history, message)
