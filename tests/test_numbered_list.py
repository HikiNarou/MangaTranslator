"""Tests for `utils.numbered_list` - the single tolerant numbered-list parser.

Background
----------
The app asks an LLM to return one numbered line per detected text element and
maps result index *i* onto sorted bubble *i*. Any parsing mistake therefore
does not merely lose text - it shifts every following translation into the
wrong speech bubble.

The reported production failure was exactly that: the model answered

    1. It seems like my injuries have completely healed.
    2. 3. You're saying that? That's a pretty strong statement.
    4. Let's go! I'm coming.

The old strict regex read `2. 3. You're saying...` as the *body* of item 2,
never saw item 3, and substituted the literal string
`[OpenAI-Compatible-Translate: Missing item 3]`, which was then painted into
the artwork while item 3's real text was drawn in the top-left bubble.

Every case below is a regression guard for that class of bug.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.numbered_list import (  # noqa: E402
    is_internal_placeholder,
    parse_numbered_list,
    parse_numbered_list_items,
    strip_internal_placeholders,
)


# ---------------------------------------------------------------------------
# (name, total_elements, raw_response, expected_items)
# ---------------------------------------------------------------------------
PARSER_CASES = [
    # --- the reported bug -------------------------------------------------
    (
        "glued index (reported bug)",
        4,
        "1. It seems like my injuries have completely healed.\n"
        "2. 3. You're saying that? That's a pretty strong statement.\n"
        "4. Let's go! I'm coming.",
        [
            "It seems like my injuries have completely healed.",
            None,
            "You're saying that? That's a pretty strong statement.",
            "Let's go! I'm coming.",
        ],
    ),
    # --- separators (P-01) ------------------------------------------------
    ("dot separator", 2, "1. hello\n2. world", ["hello", "world"]),
    ("colon separator", 2, "1: hello\n2: world", ["hello", "world"]),
    ("paren separator", 2, "1) hello\n2) world", ["hello", "world"]),
    ("dash separator", 2, "1- hello\n2- world", ["hello", "world"]),
    ("em-dash separator", 2, "1\u2014 hello\n2\u2014 world", ["hello", "world"]),
    ("full-width colon", 2, "1\uff1a hello\n2\uff1a world", ["hello", "world"]),
    # --- markdown decoration ---------------------------------------------
    ("bold marker inside", 2, "**1.** hello\n**2.** world", ["hello", "world"]),
    ("bold number only", 2, "**1**. hello\n**2**. world", ["hello", "world"]),
    ("bracketed index", 2, "[1] hello\n[2] world", ["hello", "world"]),
    # --- missing separator (P-02) ----------------------------------------
    ("no separator", 2, "1 hello\n2 world", ["hello", "world"]),
    ("mixed separators", 3, "1. first\n2 hello\n3. third", ["first", "hello", "third"]),
    # --- single-line answers (P-05) --------------------------------------
    ("single line", 3, "1. first 2. second 3. third", ["first", "second", "third"]),
    (
        "single line mixed with newline",
        3,
        "1. first\n2. second 3. third",
        ["first", "second", "third"],
    ),
    # --- code fences (P-06) ----------------------------------------------
    ("fenced block", 2, "```\n1. hello\n2. world\n```", ["hello", "world"]),
    ("trailing fence glued", 2, "1. hello\n2. world```", ["hello", "world"]),
    # --- shape / count handling ------------------------------------------
    ("fewer items than expected", 4, "1. hello\n2. world", ["hello", "world", None, None]),
    (
        "multi-line item",
        2,
        "1. hello\n   continued here\n2. world",
        ["hello continued here", "world"],
    ),
    (
        "chatty preamble",
        2,
        "Here are the translations:\n1. hello\n2. world",
        ["hello", "world"],
    ),
    ("wrapping quotes stripped", 2, '1. "hello"\n2. "world"', ["hello", "world"]),
    ("zero-based numbering", 2, "0. hello\n1. world", ["hello", "world"]),
    ("offset numbering", 3, "2. a\n3. b\n4. c", ["a", "b", "c"]),
    ("self-duplicated index", 2, "1. 1. hello\n2. world", ["hello", "world"]),
    ("duplicate index merges", 2, "1. a\n1. b\n2. c", ["a b", "c"]),
    ("triple glue", 3, "1. 2. 3. all here", [None, None, "all here"]),
    # --- content that must NOT be mistaken for a marker -------------------
    (
        "punctuation-only item survives",
        2,
        "1. .......\n2. Real text",
        [".......", "Real text"],
    ),
    (
        "decimal inside prose",
        2,
        "1. it costs 3. 5 credits\n2. ok",
        ["it costs 3. 5 credits", "ok"],
    ),
    (
        "year at line start is a continuation",
        2,
        "1. He said\n2020 was hard\n2. Next",
        ["He said 2020 was hard", "Next"],
    ),
    # --- degenerate inputs -------------------------------------------------
    ("empty response", 3, "", [None, None, None]),
    ("single element unnumbered", 1, "Just one translation.", ["Just one translation."]),
    ("unnumbered lines matching count", 2, "hello\nworld", ["hello", "world"]),
]


def test_parser_cases():
    """Every supported response shape maps onto the right index."""
    failures = []
    for name, total, raw, expected in PARSER_CASES:
        actual = parse_numbered_list(raw, total).items
        if actual != expected:
            failures.append(f"{name}: expected {expected!r}, got {actual!r}")
    assert not failures, "\n".join(failures)


def test_result_length_always_matches_total():
    """Length is a hard contract: index i must always address bubble i."""
    for name, total, raw, _expected in PARSER_CASES:
        assert len(parse_numbered_list(raw, total).items) == total, name


def test_parser_never_emits_a_marker_string():
    """A missing index is None - never a human-readable placeholder."""
    for name, total, raw, _expected in PARSER_CASES:
        for item in parse_numbered_list(raw, total).items:
            if item is None:
                continue
            assert "Missing item" not in item, name
            assert not is_internal_placeholder(item), name


def test_parse_numbered_list_items_alias():
    """The thin wrapper used by agent_router returns the plain list."""
    assert parse_numbered_list_items("1. a\n2. b", 2) == ["a", "b"]
    assert parse_numbered_list_items("", 2) == [None, None]


def test_diagnostics_report_the_unglued_index():
    """The parser tells the caller what it had to repair."""
    parsed = parse_numbered_list(
        "1. one\n2. 3. three\n4. four",
        4,
    )
    assert 3 in parsed.unglued_indices
    assert parsed.missing_indices == [2]
    assert parsed.found_count == 3
    assert "unglued" in parsed.summary() or "3" in parsed.summary()


def test_zero_total_is_safe():
    assert parse_numbered_list("1. a", 0).items == []
    assert parse_numbered_list_items("1. a", 0) == []


# ---------------------------------------------------------------------------
# Internal placeholder detection
# ---------------------------------------------------------------------------
PLACEHOLDER_CASES = [
    # Decorated provider labels - these are the ones that used to leak past
    # the pipeline's `startswith(f"[{provider}:")` guard and get rendered.
    ("[OpenAI-Compatible-Translate: Missing item 3]", True),
    ("[OpenAI-Compatible-OCR: Missing item 3]", True),
    ("[AgentRouter: Missing item 3]", True),
    ("[Google: Parse error]", True),
    ("[Notion AI: Translation failed]", True),
    ("[OCR FAILED]", True),
    ("[Empty response / no content]", True),
    ("[Translation Error: boom]", True),
    ("API Error: 500", True),
    # Real translations that merely *mention* similar words must survive.
    ("[Sound effect]", False),
    ("Missing item found!", False),
    ("Hello world", False),
    (".......", False),
    ("[!!!]", False),
]


def test_is_internal_placeholder():
    failures = []
    for value, expected in PLACEHOLDER_CASES:
        if is_internal_placeholder(value) is not expected:
            failures.append(f"{value!r}: expected {expected}")
    assert not failures, "\n".join(failures)


def test_is_internal_placeholder_handles_empty_and_none():
    """Empty input is *not* a marker - callers test emptiness separately.

    Keeping the detector strict means it can never swallow a legitimate
    translation. `_is_unrenderable_translation` in core/pipeline.py combines
    this check with an explicit emptiness test.
    """
    assert is_internal_placeholder("") is False
    assert is_internal_placeholder("   ") is False
    assert is_internal_placeholder(None) is False


def test_pipeline_guard_rejects_empty_and_markers():
    """End-to-end contract for the render guard that replaced the old
    `text.startswith(f"[{provider}:")` check."""
    from core.pipeline import _is_unrenderable_translation

    for bad in (
        "",
        "   ",
        None,
        "[OCR FAILED]",
        "[Empty response / no content]",
        "[Translation Error: boom]",
        "API Error: 500",
        "[OpenAI-Compatible-Translate: Missing item 3]",
        "[OpenAI-Compatible-OCR: Missing item 3]",
        "[AgentRouter: Missing item 3]",
    ):
        assert _is_unrenderable_translation(bad) is True, bad

    for good in ("Hello world", ".......", "[Sound effect]", "Missing item found!"):
        assert _is_unrenderable_translation(good) is False, good


def test_strip_internal_placeholders():
    values = ["good", "[AgentRouter: Missing item 2]", "also good", "[OCR FAILED]"]
    assert strip_internal_placeholders(values) == ["good", "", "also good", ""]
