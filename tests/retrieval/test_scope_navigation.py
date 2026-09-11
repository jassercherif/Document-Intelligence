"""Tests for section-tree navigation helpers used by the retry planner.

The critical contract: descending is ONLY allowed when a child title
shares a token with the question. Zero-overlap questions ("summarize
the document") must stay at the current (wider) scope instead of being
funneled into the alphabetically-first section -- the bug that made
"Summarize it" on a CV resolve to a single "Technical Skills" section.
"""
from app.services.retrieval.scope_navigation import (
    best_child_by_keyword_overlap,
    children_of,
    parent_of,
)

PATHS = [
    ("Jasser Cherif", "Education"),
    ("Jasser Cherif", "Experience"),
    ("Jasser Cherif", "Technical Skills"),
]


def test_children_of_root_returns_top_level_sections():
    assert children_of((), PATHS + [("Jasser Cherif",)]) == [
        ("Jasser Cherif",)
    ]


def test_children_of_nested_prefix():
    assert children_of(("Jasser Cherif",), PATHS) == [
        ("Jasser Cherif", "Education"),
        ("Jasser Cherif", "Experience"),
        ("Jasser Cherif", "Technical Skills"),
    ]


def test_parent_of_returns_shorter_breadcrumb():
    assert parent_of(("Jasser Cherif", "Education")) == (
        "Jasser Cherif",
    )


def test_best_child_picks_overlapping_title():
    children = [
        ("Jasser Cherif", "Education"),
        ("Jasser Cherif", "Technical Skills"),
        ("Jasser Cherif", "Experience"),
    ]

    assert (
        best_child_by_keyword_overlap(
            "What was his education?", children
        )
        == ("Jasser Cherif", "Education")
    )


def test_best_child_returns_none_when_nothing_overlaps():
    """Zero overlap must NOT choose alphabetically."""
    children = [
        ("Jasser Cherif", "Education"),
        ("Jasser Cherif", "Experience"),
        ("Jasser Cherif", "Technical Skills"),
    ]

    assert (
        best_child_by_keyword_overlap(
            "Todo sobre el documento africano?", children
        )
        is None
    )


def test_best_child_none_on_empty_list():
    assert best_child_by_keyword_overlap("anything", []) is None