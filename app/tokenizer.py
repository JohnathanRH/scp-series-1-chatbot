import re

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_STOPWORDS = {
    "the", "a", "an", "of", "and", "or", "to", "in", "is", "are", "it", "its",
    "for", "on", "with", "what", "which", "who", "how", "was", "were", "do",
    "does", "did", "be", "been", "this", "that", "these", "those", "tell",
    "me", "about", "any", "can", "you", "i", "my", "your", "please",
}


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    tokens: list[str] = []
    for token in _TOKEN_RE.findall(text.lower()):
        if not keep_stopwords and token in _STOPWORDS:
            continue
        tokens.append(token)
        if "-" in token:
            parts = [part for part in token.split("-") if part]
            if len(parts) > 1:
                tokens.extend(parts)
                if parts[0] == "scp":
                    tokens.append("-".join(parts))
    return tokens
