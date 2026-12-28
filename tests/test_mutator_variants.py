"""Mutation variants must be real mutations.

``mutate_fixture`` shipped three defects that made its output useless for the
job it exists to do — detecting a prompt patched to pass exactly the captured
wording:

1. ``_entity_swap`` ignored the rng entirely and swapped every entity on
   every pass, so ``families=("entity",)`` returned N byte-identical fixtures.
2. ``_reorder_clauses`` rejoined lookbehind-split parts with ", ", producing
   "doc;,", "short.," and trailing commas — not text a user would ever type.
3. ``_entity_swap`` replaced a sentence-initial capitalized token with
   ``[NAME_1]``, so "Summarize the report for Jane Doe." became "[NAME_1] the
   report for [NAME_2]." — a different question, not a harder one.
"""

from __future__ import annotations

import random
import re

from eval_bridge import Fixture, mutate_fixture
from eval_bridge.mutator import _entity_swap, _reorder_clauses


def _fx(prompt: str, **kw) -> Fixture:
    return Fixture(trace_id="t-001", prompt=prompt, **kw)


# ---------------------------------------------------------------------------
# Entity family: must vary, must not destroy the instruction
# ---------------------------------------------------------------------------

def test_entity_only_variants_are_not_all_identical():
    """Pre-fix this returned five byte-identical fixtures."""
    fx = _fx("Jane Doe and John Smith met Ana on 2025-09-12 about 7 invoices.")
    variants = mutate_fixture(fx, n=5, seed=0, families=("entity",))
    prompts = [v.prompt for v in variants]
    assert len(set(prompts)) > 1, f"all entity variants identical: {prompts}"


def test_entity_variants_are_deterministic_for_a_seed():
    fx = _fx("Jane Doe met John Smith on 2025-09-12 about 7 invoices.")
    a = [v.prompt for v in mutate_fixture(fx, n=8, seed=3, families=("entity",))]
    b = [v.prompt for v in mutate_fixture(fx, n=8, seed=3, families=("entity",))]
    assert a == b


def test_entity_swap_still_replaces_entities():
    fx = _fx("Jane Doe filed 7 reports on 2025-09-12.")
    variants = mutate_fixture(fx, n=8, seed=7)
    assert any("[NAME_" in v.prompt for v in variants)
    assert any("[DATE_" in v.prompt for v in variants)
    assert any("[NUM_" in v.prompt for v in variants)


def test_entity_swap_keeps_a_sentence_initial_verb():
    """The verb is the instruction; replacing it asks a different question."""
    out = _entity_swap("Summarize the report for Jane Doe.", random.Random(0))
    assert out.startswith("Summarize "), out


def test_entity_swap_keeps_a_verb_after_a_sentence_boundary():
    out = _entity_swap("Read it. Summarize the report for Jane Doe.", random.Random(0))
    assert "Summarize" in out, out


def test_entity_swap_still_swaps_a_multi_token_leading_name():
    """A capitalized run at position 0 is a name, not a verb — the
    sentence-lead guard must not exclude it. Asserted across seeds because
    entity swap replaces a random subset per pass."""
    outs = [_entity_swap("Jane Doe filed 7 reports.", random.Random(s)) for s in range(12)]
    assert any("[NAME_1]" in o for o in outs), outs


def test_entity_swap_leaves_scrubbed_pii_tokens_alone():
    fx = _fx("Contact Jane Doe at {email} on 2025-09-12.")
    for v in mutate_fixture(fx, n=8, seed=0):
        assert "{email}" in v.prompt


def test_typo_does_not_corrupt_a_scrubber_placeholder():
    """A variant carrying {emal} no longer matches the scrubber's vocabulary."""
    from eval_bridge.mutator import _typo

    for seed in range(40):
        out = _typo("Contact Jane Doe at {email} on 2025-09-12.", random.Random(seed))
        assert "{email}" in out, (seed, out)


def test_typo_does_not_corrupt_any_placeholder_kind():
    from eval_bridge.mutator import _typo

    text = "ping {email} from {ip} with {api_token} card {credit_card} ssn {ssn}"
    for seed in range(40):
        out = _typo(text, random.Random(seed))
        for token in ("{email}", "{ip}", "{api_token}", "{credit_card}", "{ssn}"):
            assert token in out, (seed, token, out)


def test_typo_still_mutates_prose_next_to_a_placeholder():
    """The guard must not disable the family entirely."""
    from eval_bridge.mutator import _typo

    outs = {_typo("Contact Jane Doe at {email} on 2025-09-12.", random.Random(s))
            for s in range(40)}
    assert len(outs) > 1, outs


# ---------------------------------------------------------------------------
# Reorder family: must not manufacture punctuation
# ---------------------------------------------------------------------------

def test_reorder_does_not_double_punctuation():
    """Pre-fix: "Summarize the doc;, Be brief., keep it short."."""
    for text in (
        "Summarize the doc; keep it short. Be brief.",
        "Read the file, extract names, and return JSON.",
        "Do A, then B, then C",
    ):
        for seed in range(6):
            out = _reorder_clauses(text, random.Random(seed))
            assert ";, " not in out, (text, out)
            assert "., " not in out, (text, out)
            assert ",," not in out, (text, out)


def test_reorder_does_not_leave_a_trailing_comma():
    for seed in range(6):
        out = _reorder_clauses("Do A, then B, then C", random.Random(seed))
        assert not out.endswith(","), out


def test_reorder_still_reorders():
    text = "first clause, second clause, third clause, fourth clause"
    outs = {_reorder_clauses(text, random.Random(s)) for s in range(8)}
    assert len(outs) > 1
    assert any(o != text for o in outs)


def test_reorder_preserves_the_opening_clause():
    text = "first clause, second clause, third clause"
    for seed in range(6):
        assert _reorder_clauses(text, random.Random(seed)).startswith("first clause")


def test_reorder_leaves_single_clause_text_alone():
    assert _reorder_clauses("only one clause", random.Random(0)) == "only one clause"


# ---------------------------------------------------------------------------
# Variant-level dedup
# ---------------------------------------------------------------------------

def test_variants_are_not_verbatim_copies_of_the_source():
    fx = _fx("Summarize the Q3 sales report for Jane Doe on 2025-09-12 with 7 rows.")
    variants = mutate_fixture(fx, n=5, seed=0)
    copies = [v.trace_id for v in variants if v.prompt == fx.prompt]
    assert copies == [], f"variants identical to source: {copies}"


def test_variant_trace_ids_stay_distinct_and_ordered():
    variants = mutate_fixture(_fx("Summarize the report for Jane Doe."), n=5, seed=0)
    assert [v.trace_id for v in variants] == [f"t-001.m{i}" for i in range(1, 6)]


def test_dedup_does_not_break_the_n_clamp():
    assert len(mutate_fixture(_fx("Summarize the report."), n=999, seed=0)) == 32
    assert mutate_fixture(_fx("Summarize the report."), n=0, seed=0) == []


def test_unknown_family_still_returns_n_variants():
    variants = mutate_fixture(_fx("Summarize the report."), n=4, seed=0, families=("nonsense",))
    assert len(variants) == 4


def test_variant_assertion_hygiene_is_unchanged():
    fx = _fx("Summarize the report for Jane Doe.",
             expected_substrings=["Jane Doe"],
             forbidden_substrings=["BEGIN PRIVATE KEY"])
    for v in mutate_fixture(fx, n=6, seed=0):
        assert v.expected_substrings == []
        assert v.forbidden_substrings == ["BEGIN PRIVATE KEY"]


def test_no_variant_contains_a_placeholder_mashup():
    """A placeholder must be well-formed, never a half-replaced span."""
    fx = _fx("Jane Doe and John Smith met on 2025-09-12 for 7 invoices.")
    for v in mutate_fixture(fx, n=16, seed=1):
        for m in re.finditer(r"\[[A-Z]+_\d+\]", v.prompt):
            assert re.fullmatch(r"\[(NAME|DATE|NUM)_\d+\]", m.group(0)), m.group(0)
