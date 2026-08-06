"""Tests for the `find_optimal_layout` graceful-degradation ladder.

Background
----------
`find_optimal_layout` used to raise `RenderingError` the instant nothing
fitted at the configured `min_font_size`. `core/pipeline.py` catches that
error and keeps the *cleaned* bubble, so the translation was silently thrown
away and the reader saw an EMPTY balloon - the exact symptom reported for the
short string "......" at min size 8.

The fix adds three stages:

  1. the original binary search over [min_font_size, max_font_size];
  2. an emergency shrink down to `EMERGENCY_MIN_FONT_SIZE`;
  3. a last-resort pass with a bounded overflow tolerance.

Plus input sanitising, because a user can set min > max in the UI, which
made the binary-search loop never execute at all.

These tests drive the ladder through a fake `check_fit`, so they exercise the
real control flow without needing Skia/HarfBuzz to be installed.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.text import layout_engine  # noqa: E402
from utils.exceptions import RenderingError  # noqa: E402


def _fake_fit(size):
    """Minimal payload shaped like the real `check_fit` return value."""
    return {
        "lines": [{"text": "x", "size": size}],
        "metrics": {"ascent": -size, "descent": size * 0.25},
        "max_line_width": float(size),
        "line_height": float(size),
        "block_height": float(size),
    }


def _install_check_fit(monkeypatch, predicate):
    """Replace `check_fit` with `predicate(size, width, height) -> bool`."""
    calls = []

    def fake_check_fit(
        font_size,
        text,
        max_width,
        max_height,
        *args,
        **kwargs,
    ):
        calls.append((font_size, max_width, max_height))
        if predicate(font_size, max_width, max_height):
            return _fake_fit(font_size)
        return None

    monkeypatch.setattr(layout_engine, "check_fit", fake_check_fit)
    return calls


def _layout(**overrides):
    kwargs = dict(
        text=".......",
        max_render_width=100.0,
        max_render_height=40.0,
        regular_hb_face=None,
        regular_typeface=None,
        loaded_hb_faces={},
        features_to_enable={},
        min_font_size=8,
        max_font_size=16,
    )
    kwargs.update(overrides)
    return layout_engine.find_optimal_layout(**kwargs)


# ---------------------------------------------------------------------------
# Stage 1 - unchanged happy path
# ---------------------------------------------------------------------------


def test_picks_the_largest_size_that_fits(monkeypatch):
    """Binary search behaviour must be identical to before the fix."""
    _install_check_fit(monkeypatch, lambda size, w, h: size <= 12)
    result = _layout()
    assert result["font_size"] == 12
    assert result["fit_mode"] == "normal"


def test_uses_max_size_when_everything_fits(monkeypatch):
    _install_check_fit(monkeypatch, lambda size, w, h: True)
    result = _layout()
    assert result["font_size"] == 16
    assert result["fit_mode"] == "normal"


def test_never_exceeds_max_font_size(monkeypatch):
    calls = _install_check_fit(monkeypatch, lambda size, w, h: True)
    _layout(min_font_size=8, max_font_size=16)
    assert max(c[0] for c in calls) <= 16


# ---------------------------------------------------------------------------
# Stage 2 - emergency shrink (the reported empty-bubble bug)
# ---------------------------------------------------------------------------


def test_shrinks_below_min_instead_of_leaving_bubble_empty(monkeypatch):
    """Nothing fits at 8, but 6 does -> render at 6 rather than raising."""
    _install_check_fit(monkeypatch, lambda size, w, h: size <= 6)
    result = _layout(min_font_size=8, max_font_size=16)
    assert result["font_size"] == 6
    assert result["fit_mode"] == "emergency_shrink"
    assert result["lines"]


def test_emergency_shrink_stops_at_the_hard_floor(monkeypatch):
    """The engine must not descend into illegible territory."""
    calls = _install_check_fit(monkeypatch, lambda size, w, h: False)
    with pytest.raises(RenderingError):
        _layout(min_font_size=8, max_font_size=16)
    assert min(c[0] for c in calls) >= layout_engine.ABSOLUTE_MIN_FONT_SIZE


def test_emergency_shrink_can_be_disabled(monkeypatch):
    """The escape hatch restores the strict pre-fix behaviour."""
    _install_check_fit(monkeypatch, lambda size, w, h: size <= 6)
    monkeypatch.setattr(layout_engine, "ENABLE_EMERGENCY_SHRINK", False)
    with pytest.raises(RenderingError):
        _layout(min_font_size=8, max_font_size=16)


# ---------------------------------------------------------------------------
# Stage 3 - bounded overflow
# ---------------------------------------------------------------------------


def test_tolerates_bounded_overflow_as_a_last_resort(monkeypatch):
    """Only a taller box works -> accept the overflow, keep the text."""
    _install_check_fit(monkeypatch, lambda size, w, h: h > 40.0)
    result = _layout(min_font_size=8, max_font_size=16)
    assert result["fit_mode"] == "overflow_tolerated"
    assert result["lines"]


def test_overflow_is_bounded(monkeypatch):
    """The relaxed box must stay within the documented tolerances."""
    calls = _install_check_fit(monkeypatch, lambda size, w, h: False)
    with pytest.raises(RenderingError):
        _layout(min_font_size=8, max_font_size=16)
    assert max(c[1] for c in calls) <= 100.0 * layout_engine.EMERGENCY_WIDTH_TOLERANCE
    assert max(c[2] for c in calls) <= 40.0 * layout_engine.EMERGENCY_HEIGHT_TOLERANCE


# ---------------------------------------------------------------------------
# Input sanitising
# ---------------------------------------------------------------------------


def test_inverted_min_max_is_swapped_not_fatal(monkeypatch):
    """min > max used to skip the search entirely and blank the bubble."""
    _install_check_fit(monkeypatch, lambda size, w, h: True)
    result = _layout(min_font_size=20, max_font_size=10)
    assert result["font_size"] == 20
    assert result["lines"]


def test_zero_and_negative_sizes_are_clamped(monkeypatch):
    calls = _install_check_fit(monkeypatch, lambda size, w, h: True)
    result = _layout(min_font_size=0, max_font_size=0)
    assert result["font_size"] >= layout_engine.ABSOLUTE_MIN_FONT_SIZE
    assert all(c[0] >= layout_engine.ABSOLUTE_MIN_FONT_SIZE for c in calls)

    calls.clear()
    result = _layout(min_font_size=-5, max_font_size=12)
    assert result["font_size"] == 12
    assert all(c[0] >= layout_engine.ABSOLUTE_MIN_FONT_SIZE for c in calls)


def test_non_numeric_sizes_fall_back_to_defaults(monkeypatch):
    _install_check_fit(monkeypatch, lambda size, w, h: True)
    result = _layout(min_font_size=None, max_font_size=None)
    assert result["font_size"] == 16


def test_empty_text_still_raises(monkeypatch):
    """Genuinely impossible input keeps raising - no silent success."""
    _install_check_fit(monkeypatch, lambda size, w, h: True)
    with pytest.raises(RenderingError):
        _layout(text="   ")
