"""Robust numbered-list parsing for batched LLM responses.

Why this module exists
----------------------
Every batch translation / OCR request asks the model to answer with one
numbered line per text element::

    1. It seems like my injuries have completely healed.
    2. ......
    3. You're saying that? That's a pretty strong statement.
    4. Let's go! I'm coming.

The rendering pipeline maps answer *index i* onto *bubble i* (bubbles are
sorted into reading order beforehand). That makes the parser the single most
safety-critical piece of glue in the whole app: **one mis-parsed index shifts
every following bubble**, which is exactly the "missing item / wrong bubble"
class of defect.

Historically there were two independent parsers with different capabilities:

* a strict regex in ``core/services/translation.py`` used by most providers,
  which only accepted ``N.`` / ``N:``, could not split two items that share a
  physical line, and injected a *renderable* ``[Provider: Missing item N]``
  string into the output; and
* a tolerant line scanner in ``utils/endpoints/agent_router.py`` used only by
  AgentRouter / Notion AI, which silently discarded text when a line started
  with an index but no separator.

The strict parser produced this real-world failure::

    2. 3. You're saying that? That's a pretty strong statement.

  -> item 2 == "3. You're saying that? ..."   (glued index, wrong bubble)
  -> item 3 == missing                        ("Missing item 3" painted in art)

``utils.numbered_list`` is now the *single source of truth* (P-12) used by
both call sites. It is deliberately dependency-free (stdlib only) so it can be
unit-tested without torch/cv2/skia present.

Design rules
------------
1. **Never invent renderable text.** A missing index is ``None``. Callers turn
   that into "leave the bubble untouched" — never into painted marker text
   (P-03).
2. **Never let one malformed line eat the next item** (P-02).
3. **Accept every separator LLMs actually emit** (P-01):
   ``. : ) ] - - -  . : , ,`` plus bold/italic/backtick wrappers and
   full-width variants.
4. **Split items that share a line** even when the rest of the response is
   multi-line (P-05) - this is the glued-index defect.
5. **Reject false positives** using a monotonic-index rule, so prose such as
   ``"it costs 3. 5 credits"`` is not mistaken for item 3.
6. **Repair recoverable numbering damage** (0-based lists, uniformly shifted
   lists, duplicated own index) instead of dropping data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

__all__ = [
    "ParsedNumberedList",
    "parse_numbered_list",
    "parse_numbered_list_items",
    "is_internal_placeholder",
    "strip_internal_placeholders",
    "INTERNAL_PLACEHOLDER_KEYWORDS",
]


# ---------------------------------------------------------------------------
# Internal placeholder detection
# ---------------------------------------------------------------------------
# Strings the app generates for itself when something went wrong. They must
# NEVER reach the renderer. The old pipeline guard compared against the exact
# prefix ``f"[{provider}:"`` which silently failed for the decorated provider
# labels used by the two-step flow (``"OpenAI-Compatible-Translate"`` /
# ``"...-OCR"``), so ``[OpenAI-Compatible-Translate: Missing item 3]`` was
# painted straight into the artwork. Detection is now keyword based and
# provider agnostic.
INTERNAL_PLACEHOLDER_KEYWORDS: Tuple[str, ...] = (
    "missing item",
    "parse error",
    "parsing error",
    "ocr failed",
    "ocr error",
    "translation failed",
    "translation error",
    "empty response",
    "no content",
    "api error",
    "api call failed",
    "request failed",
    "invalid response",
    "no response",
)

_BRACKETED_RE = re.compile(r"^\[(?P<body>[^\[\]]*)\]$", re.DOTALL)


def is_internal_placeholder(text: Optional[str]) -> bool:
    """Return True when ``text`` is an internally generated error marker.

    Only fully bracketed strings are considered, so a legitimate translation
    such as ``"[Sound effect]"`` or ``"Missing item found at last!"`` is not
    swallowed by accident.

    >>> is_internal_placeholder("[OpenAI-Compatible-Translate: Missing item 3]")
    True
    >>> is_internal_placeholder("[OCR FAILED]")
    True
    >>> is_internal_placeholder("[Sound effect]")
    False
    >>> is_internal_placeholder("Missing item 3")
    False
    """
    if not isinstance(text, str):
        return False
    stripped = text.strip()
    if not stripped:
        return False
    match = _BRACKETED_RE.match(stripped)
    if match is None:
        # `API Error: ...` is emitted unbracketed by a few endpoints.
        return stripped.lower().startswith("api error")
    body = match.group("body").lower()
    return any(keyword in body for keyword in INTERNAL_PLACEHOLDER_KEYWORDS)


def strip_internal_placeholders(texts: List[Optional[str]]) -> List[str]:
    """Replace internal error markers with empty strings (never render them)."""
    return [
        "" if (t is None or is_internal_placeholder(t)) else t for t in texts
    ]


# ---------------------------------------------------------------------------
# Marker grammar
# ---------------------------------------------------------------------------
_EMPHASIS = r"(?:\*{1,3}|_{1,3}|`{1,3})"
_OPEN_BRACKET = r"[\(\[\{\uff08\u3010]"
_CLOSE_BRACKET = r"[\)\]\}\uff09\u3011]"
# ASCII . : , -  plus en/em dash, full-width . : , and CJK ideographic comma.
_SEPARATOR = r"[.:,\-\u2013\u2014\uff0e\u3002\uff1a\uff0c\u3001]"

_MARKER_RE = re.compile(
    r"""
    (?:^|(?<=[\s\u3000]))                     # start of line, or after space
    (?P<marker>
        (?:""" + _EMPHASIS + r"""[ \t]*)?      # **  __  `
        (?:""" + _OPEN_BRACKET + r"""[ \t]*)?  # (  [  {
        (?P<num>\d{1,3})
        [ \t]*
        (?P<sep1>""" + _CLOSE_BRACKET + r"|" + _SEPARATOR + r"""{1,2})?
        (?:                                    # `**1**.` style: the emphasis
            [ \t]*""" + _EMPHASIS + r"""       # closes *before* the separator
            [ \t]*
            (?P<sep2>""" + _CLOSE_BRACKET + r"|" + _SEPARATOR + r"""{1,2})?
        )?
    )
    (?P<gap>[ \t\u3000]*)
    """,
    re.VERBOSE,
)

# A leading index the model repeated inside its own item text ("1. 1. hi").
_LEADING_INDEX_RE = re.compile(
    r"^[ \t]*(?:" + _EMPHASIS + r"[ \t]*)?(?:" + _OPEN_BRACKET + r"[ \t]*)?"
    r"(?P<num>\d{1,3})[ \t]*"
    r"(?:" + _CLOSE_BRACKET + r"|" + _SEPARATOR + r"{1,2})"
    r"[ \t]*(?:" + _EMPHASIS + r")?[ \t]*"
)

_FENCE_LINE_RE = re.compile(r"^\s*`{3,}[a-zA-Z0-9_+-]*\s*$")
_QUOTE_PAIRS = (
    ('"', '"'),
    ("'", "'"),
    ("\u201c", "\u201d"),
    ("\u2018", "\u2019"),
    ("\u300c", "\u300d"),
    ("\u300e", "\u300f"),
)

# Guards against reading "3." in "...costs 3. 5 credits" as an item marker.
_DIGIT_TAIL_RE = re.compile(r"[0-9\uff10-\uff19]$")


@dataclass
class ParsedNumberedList:
    """Result of :func:`parse_numbered_list`.

    ``items`` always has exactly ``total`` entries; a missing index is
    ``None`` (never a renderable placeholder string).
    """

    items: List[Optional[str]]
    total: int
    found_indices: List[int] = field(default_factory=list)
    duplicate_indices: List[int] = field(default_factory=list)
    out_of_range_indices: List[int] = field(default_factory=list)
    unglued_indices: List[int] = field(default_factory=list)
    repaired_own_index: List[int] = field(default_factory=list)
    used_positional_fallback: bool = False
    renumbered: bool = False

    @property
    def missing_indices(self) -> List[int]:
        """1-based indices with no usable text."""
        return [i + 1 for i, v in enumerate(self.items) if not v]

    @property
    def found_count(self) -> int:
        return sum(1 for v in self.items if v)

    def summary(self) -> str:
        """Compact, log-friendly description of what happened."""
        parts = [f"{self.found_count}/{self.total} items"]
        if self.missing_indices:
            parts.append(f"missing={self.missing_indices}")
        if self.unglued_indices:
            parts.append(f"unglued={self.unglued_indices}")
        if self.duplicate_indices:
            parts.append(f"duplicate={self.duplicate_indices}")
        if self.out_of_range_indices:
            parts.append(f"out_of_range={self.out_of_range_indices}")
        if self.repaired_own_index:
            parts.append(f"stripped_self_index={self.repaired_own_index}")
        if self.renumbered:
            parts.append("renumbered")
        if self.used_positional_fallback:
            parts.append("positional_fallback")
        return ", ".join(parts)


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------
def _normalize(response_text: str) -> str:
    """Strip BOM, normalise newlines and remove markdown code fences."""
    text = response_text.replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln for ln in text.split("\n") if not _FENCE_LINE_RE.match(ln)]
    text = "\n".join(lines)
    # A fence glued to the final item ("...last item```").
    text = re.sub(r"`{3,}\s*$", "", text)
    return text.strip("\n")


def _strip_wrapping_quotes(text: str) -> str:
    out = text.strip()
    for open_q, close_q in _QUOTE_PAIRS:
        if len(out) >= 2 and out.startswith(open_q) and out.endswith(close_q):
            inner = out[len(open_q) : -len(close_q)].strip()
            # Only unwrap when the quotes really enclose the whole string.
            if close_q not in inner:
                return inner
    return out


def _clean_item(text: str) -> str:
    lines = [ln.strip() for ln in text.split("\n")]
    joined = " ".join(ln for ln in lines if ln)
    joined = re.sub(r"[ \t\u3000]{2,}", " ", joined).strip()
    return _strip_wrapping_quotes(joined)


# ---------------------------------------------------------------------------
# Marker scanning
# ---------------------------------------------------------------------------
@dataclass
class _Marker:
    index: int
    start: int  # global offset where the marker begins
    text_start: int  # global offset where the item text begins
    line_start: bool


def _scan_markers(text: str, total: int) -> List[_Marker]:
    """Find every plausible ``N.`` marker, in document order.

    Acceptance rules (see module docstring):

    * line-start **with** separator - index must be strictly increasing;
    * line-start **without** separator - index must be exactly the next one
      (recovers ``"2 hello"`` without letting random prose hijack a slot);
    * mid-line - requires a separator, a non-empty remainder on that line and
      an index exactly one greater than the previous accepted one. This is
      what splits the glued ``"2. 3. You're saying that?"`` response.
    """
    markers: List[_Marker] = []
    last_accepted: Optional[int] = None
    expected_next = 1
    offset = 0

    for raw_line in text.split("\n"):
        line_len = len(raw_line)
        for match in _MARKER_RE.finditer(raw_line):
            num = int(match.group("num"))
            has_sep = bool(match.group("sep1") or match.group("sep2"))
            start = match.start("marker")
            at_line_start = raw_line[:start].strip() == ""
            remainder = raw_line[match.end() :].strip()

            if at_line_start:
                # Tolerate 0-based and slightly shifted lists; the repair pass
                # below realigns them when the count works out.
                if not (0 <= num <= total + 2):
                    continue
                if has_sep:
                    # Only a strictly *decreasing* index is rejected. An equal
                    # index is a duplicate the model emitted twice; merging it
                    # is better than letting a stray `1.` leak into the art.
                    if last_accepted is not None and num < last_accepted:
                        continue
                else:
                    if not remainder:
                        continue
                    if last_accepted is None:
                        if num not in (0, 1):
                            continue
                    elif num != expected_next:
                        continue
            else:
                # Mid-line markers are the risky ones - keep them strict.
                if not has_sep or not remainder:
                    continue
                if not (1 <= num <= total):
                    continue
                if last_accepted is None or num != last_accepted + 1:
                    continue
                before = raw_line[:start].rstrip()
                if _DIGIT_TAIL_RE.search(before):
                    continue

            markers.append(
                _Marker(
                    index=num,
                    start=offset + start,
                    text_start=offset + match.end(),
                    line_start=at_line_start,
                )
            )
            last_accepted = num
            expected_next = num + 1

        offset += line_len + 1  # +1 for the '\n' removed by split

    return markers


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def parse_numbered_list(
    response_text: Optional[str], total_elements: int
) -> ParsedNumberedList:
    """Parse a numbered LLM answer into exactly ``total_elements`` slots.

    Args:
        response_text: Raw model output.
        total_elements: Number of text elements that were sent.

    Returns:
        A :class:`ParsedNumberedList`. ``items`` has one entry per element;
        unparseable slots are ``None``.
    """
    total = max(0, int(total_elements))
    if total == 0:
        return ParsedNumberedList(items=[], total=0)

    empty = ParsedNumberedList(items=[None] * total, total=total)
    if not response_text or not response_text.strip():
        return empty

    text = _normalize(response_text)
    if not text.strip():
        return empty

    markers = _scan_markers(text, total)

    # -- no usable numbering -------------------------------------------------
    if not markers:
        blocks = [b.strip() for b in text.split("\n") if b.strip()]
        if total == 1:
            cleaned = _clean_item(text)
            return ParsedNumberedList(
                items=[cleaned or None],
                total=1,
                found_indices=[1] if cleaned else [],
                used_positional_fallback=True,
            )
        if len(blocks) == total:
            items = [_clean_item(b) or None for b in blocks]
            return ParsedNumberedList(
                items=items,
                total=total,
                found_indices=[i + 1 for i, v in enumerate(items) if v],
                used_positional_fallback=True,
            )
        return empty

    # -- slice the raw text between consecutive markers ----------------------
    raw_pairs: List[Tuple[int, str]] = []
    for position, marker in enumerate(markers):
        end = (
            markers[position + 1].start
            if position + 1 < len(markers)
            else len(text)
        )
        raw_pairs.append((marker.index, text[marker.text_start : end]))

    unglued = [
        m.index
        for m in markers
        if not m.line_start  # split out of a shared physical line
    ]

    # -- repair uniformly shifted / 0-based numbering ------------------------
    renumbered = False
    indices = [idx for idx, _ in raw_pairs]
    strictly_increasing = all(b > a for a, b in zip(indices, indices[1:]))
    if (
        len(raw_pairs) == total
        and strictly_increasing
        and indices != list(range(1, total + 1))
    ):
        # The model produced the right *number* of items with the wrong
        # labels (0-based, started at 2, ...). Document order is reliable, so
        # realign positionally rather than throwing data away.
        raw_pairs = [(i + 1, body) for i, (_, body) in enumerate(raw_pairs)]
        renumbered = True

    # -- accumulate ----------------------------------------------------------
    collected: Dict[int, str] = {}
    duplicates: List[int] = []
    out_of_range: List[int] = []

    for idx, body in raw_pairs:
        cleaned = _clean_item(body)
        if not (1 <= idx <= total):
            if cleaned:
                out_of_range.append(idx)
            continue
        if idx in collected:
            duplicates.append(idx)
            if cleaned:
                collected[idx] = (collected[idx] + " " + cleaned).strip()
            continue
        collected[idx] = cleaned

    # -- strip an index the model repeated inside its own text ---------------
    repaired_own: List[int] = []
    for idx, value in list(collected.items()):
        if not value:
            continue
        match = _LEADING_INDEX_RE.match(value)
        if match and int(match.group("num")) == idx:
            rest = value[match.end() :].strip()
            if rest:
                collected[idx] = rest
                repaired_own.append(idx)

    items: List[Optional[str]] = [collected.get(i) or None for i in range(1, total + 1)]

    return ParsedNumberedList(
        items=items,
        total=total,
        found_indices=[i + 1 for i, v in enumerate(items) if v],
        duplicate_indices=sorted(set(duplicates)),
        out_of_range_indices=sorted(set(out_of_range)),
        unglued_indices=sorted(set(unglued)),
        repaired_own_index=sorted(set(repaired_own)),
        renumbered=renumbered,
    )


def parse_numbered_list_items(
    response_text: Optional[str], total_elements: int
) -> List[Optional[str]]:
    """Convenience wrapper returning only the item list."""
    return parse_numbered_list(response_text, total_elements).items
