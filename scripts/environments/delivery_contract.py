"""Render reviewed delivery phrasing without giving the rewriter control of task facts."""

import re
from collections import Counter
from dataclasses import dataclass

_SLOT = re.compile(r"(?<!\w)\[\[([A-Z_]+)\]\](?!\w)")
_SKELETON = re.compile(r"[A-Za-z\n ,.!?:;()'’\-–—•]+")
_WORD = re.compile(r"[a-z]+")
# Outside the slots a draft may organize, link or soften the clauses, not add an action.
DELIVERY_CONNECTORS = frozenset(
    """
    a about after all also and as at before begin briefly by clear close could covered details finally
    d following for from here how i in it its later lead let like me next now off onto
    on order out over part pass please point put quick ready remember separately so start
    step take that the them then these this those through to together up want way we what
    which with would you your
    """.split()
)
_BOUNDARY = re.compile(r"[.!?;:]|\n")


@dataclass(frozen=True)
class DeliveryContract:
    shape: str
    facts: dict[str, str]
    fallback: str

    def rejection(self, draft):
        """Accept each fact once, with only connective prose and punctuation around it."""
        if Counter(_SLOT.findall(draft)) != Counter(self.facts.keys()) or "]][[" in draft:
            return "delivery slots must each appear exactly once"
        skeleton = _SLOT.sub(" ", draft)
        if not _SKELETON.fullmatch(skeleton) or not draft.endswith((".", "?", "!")) or len(skeleton.split()) > 75:
            return "invalid delivery prose or literal outside a slot"
        if set(_WORD.findall(skeleton.casefold())) - DELIVERY_CONNECTORS:
            return "non-connective wording outside delivery slots"
        return None

    def render(self, draft):
        """Substitute typed facts and capitalize a fact at the start of a sentence or bullet."""

        def fill(match):
            fact = self.facts[match[1]]
            prefix = draft[: match.start()].rstrip(" \t-•")
            return fact[:1].upper() + fact[1:] if not prefix or prefix[-1] in ".!?\n" else fact

        return _SLOT.sub(fill, draft)


def delivery_structure(draft: str) -> tuple[str, ...]:
    """Fingerprint clause breaks and fact order without counting word swaps as diversity."""
    parts = _SLOT.split(draft)
    signature = [parts[1]]
    for gap, slot in zip(parts[2:-1:2], parts[3::2], strict=True):
        signature.extend(("line" if "\n" in gap else "clause" if _BOUNDARY.search(gap) else "inline", slot))
    return tuple(signature)


def _one_paragraph(text):
    lines = [line.strip().lstrip("-• ").strip() for line in text.splitlines() if line.strip()]
    return " ".join(
        line if i == len(lines) - 1 or line.endswith((".", "?", "!", ";", ":")) else line + ";"
        for i, line in enumerate(lines)
    )


def join_delivery(request: str, contract: str, placement: str) -> str:
    """Attach delivery before, after, or inside the request as one paragraph."""
    if placement == "before":
        return f"{contract}\n\n{request}"
    if placement == "after":
        return f"{request}\n\n{contract}"
    clauses = re.split(r"(?<=[.!?;])\s+", _one_paragraph(request), maxsplit=1)
    return " ".join((clauses[0], _one_paragraph(contract), *clauses[1:]))
