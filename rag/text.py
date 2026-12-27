import re

STOPWORDS = set(
    "a an the is are was were be been of to in on for and or if it its this that with by as at from "
    "what when where which who whom how many much can could do does did may must shall will would "
    "i my me we our you your they their there any have has had not no".split()
)


def stem(word: str) -> str:
    """Very light stemmer so that 'fees' matches 'fee' and 'returned' matches 'return'."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if s.strip()]
