"""Text normalisation shared by the BM25 index and the query side.

Keeps "scp-173" as one token *and* indexes its parts, so a question written
"SCP-173", "SCP 173" or "173" all reach the same document.
"""

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_STOPWORDS = {
    "the", "a", "an", "of", "and", "or", "to", "in", "is", "are", "it", "its",
    "for", "on", "with", "what", "which", "who", "how", "was", "were", "do",
    "does", "did", "be", "been", "this", "that", "these", "those", "tell",
    "me", "about", "any", "can", "you", "i", "my", "your", "please",
}


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    """Lowercase, split on non-alphanumerics, keep hyphenated ids together."""
    tokens: list[str] = []
    for token in _TOKEN_RE.findall(text.lower()):
        if not keep_stopwords and token in _STOPWORDS:
            continue
        tokens.append(token)
        if "-" in token:
            parts = [part for part in token.split("-") if part]
            if len(parts) > 1:
                tokens.extend(parts)
                # "scp-173" also matches a query that says "scp 173".
                if parts[0] == "scp":
                    tokens.append("-".join(parts))
    return tokens
