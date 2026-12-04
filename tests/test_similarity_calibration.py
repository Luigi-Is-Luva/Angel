"""Similarity is calibrated onto 0-1 before it is weighted.

A term's real influence on the ranking is its weight times its spread across
the candidates. Raw cosine similarity for one query clusters in a narrow band
(nomic-embed-text: roughly 0.55-0.75), so "50% similarity" moved the ranking
less than the 35% axis term spanning 0-1. Each backend's raw value is now
mapped from fixed bounds (SIMILARITY_BOUNDS) onto 0-1.

Expected values are computed from SIMILARITY_BOUNDS rather than written as
literals, so re-measuring the bounds (scripts/calibrate_similarity.py) does not
break these tests. What they pin is the behaviour.
"""

from __future__ import annotations

import math

import pytest

from angel_filter.constraints import QueryConstraints
from angel_filter.providers.base import ProviderResult
from angel_filter.ranker import (
    SIMILARITY_BOUNDS,
    SPONSORED_PENALTY,
    W_SIMILARITY,
    QueryIntent,
    Ranker,
    _assemble_score,
    _calibrate_similarity,
)
from tests.test_ranker_embeddings import StubRanker

BACKENDS = sorted(SIMILARITY_BOUNDS)


def _unit(cosine: float) -> list[float]:
    """A 2-D unit vector at exactly `cosine` to the query vector [1, 0]."""
    return [cosine, math.sqrt(1.0 - cosine * cosine)]


# --- The mapping ---------------------------------------------------------------------

@pytest.mark.parametrize("backend", BACKENDS)
def test_bounds_are_a_real_range(backend):
    low, high = SIMILARITY_BOUNDS[backend]
    assert -1.0 <= low < high <= 1.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_bounds_map_onto_zero_to_one(backend):
    low, high = SIMILARITY_BOUNDS[backend]
    assert _calibrate_similarity(low, backend) == pytest.approx(0.0)
    assert _calibrate_similarity(high, backend) == pytest.approx(1.0)
    assert _calibrate_similarity((low + high) / 2, backend) == pytest.approx(0.5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_values_outside_the_bounds_are_clamped(backend):
    low, high = SIMILARITY_BOUNDS[backend]
    assert _calibrate_similarity(low - 0.3, backend) == 0.0
    assert _calibrate_similarity(high + 0.3, backend) == 1.0


def test_every_backend_rank_can_use_has_bounds():
    """rank() calibrates with "ollama", "openai" or "keyword"; a missing entry is a KeyError mid-search."""
    assert {"ollama", "openai", "keyword"} <= set(SIMILARITY_BOUNDS)


# --- Wiring: both scoring paths calibrate ---------------------------------------------
# The embedding and keyword loops each compute their own similarity, and past
# changes to this file have updated one loop and missed the other.

@pytest.mark.asyncio
async def test_embedding_path_calibrates_and_reports_the_raw_cosine():
    low, high = SIMILARITY_BOUNDS["ollama"]
    raw = low + 0.3 * (high - low)
    ranker = StubRanker({"lunch": [1.0, 0.0], "Cafe": _unit(raw)})

    [ranked] = await ranker.rank("lunch", [ProviderResult(title="Cafe", snippet="", provider="a")])

    b = ranked.score_breakdown
    assert b["similarity_raw"] == pytest.approx(raw, abs=1e-4)
    assert b["similarity"] == pytest.approx(_calibrate_similarity(raw, "ollama"), abs=1e-4)
    assert b["similarity_weighted"] == pytest.approx(W_SIMILARITY * b["similarity"], abs=1e-4)


@pytest.mark.asyncio
async def test_keyword_path_calibrates_and_reports_the_raw_overlap():
    ranker = Ranker()
    ranker._ollama_available = False
    ranker._openai_available = False

    # One of the query's three terms appears in the result.
    [ranked] = await ranker.rank(
        "cheap pizza lunch",
        [ProviderResult(title="Pizza place", snippet="", provider="a")],
    )

    b = ranked.score_breakdown
    assert b["similarity_raw"] == pytest.approx(1 / 3, abs=1e-4)
    assert b["similarity"] == pytest.approx(_calibrate_similarity(1 / 3, "keyword"), abs=1e-4)


# --- What calibration is for ------------------------------------------------------------

@pytest.mark.asyncio
async def test_similarity_carries_its_full_weight_across_the_band():
    """Two results at the bottom and top of the band differ by all of W_SIMILARITY.

    Before calibration they differed by W_SIMILARITY x (high - low), about 0.2
    of the stated 0.5 for nomic-embed-text, so similarity barely moved the
    ranking next to the axis term.
    """
    low, high = SIMILARITY_BOUNDS["ollama"]
    ranker = StubRanker({"lunch": [1.0, 0.0], "Strong": _unit(high), "Weak": _unit(low)})

    ranked = await ranker.rank("lunch", [
        ProviderResult(title="Strong", snippet="", provider="a"),
        ProviderResult(title="Weak", snippet="", provider="b"),
    ])

    by_title = {r.result.title: r.score for r in ranked}
    assert by_title["Strong"] - by_title["Weak"] == pytest.approx(W_SIMILARITY, abs=1e-3)


@pytest.mark.asyncio
async def test_a_results_score_does_not_depend_on_the_other_results():
    """Why the bounds are fixed rather than each query's own min and max.

    With per-query min-max, an unrelated outlier would stretch the range and
    shift everyone else's similarity, and could reorder them.
    """
    vectors = {
        "lunch": [1.0, 0.0, 0.0],
        "Cafe": _unit(0.7) + [0.0],
        "Deli": [0.6, -0.8, 0.0],        # far enough from Cafe not to cluster
        "Unrelated": [0.0, 0.0, 1.0],   # orthogonal: no similarity, no cluster
    }
    ranker = StubRanker(vectors)
    pair = [
        ProviderResult(title="Cafe", snippet="", provider="a", price=12.0),
        ProviderResult(title="Deli", snippet="", provider="b", price=9.0),
    ]

    alone = await ranker.rank("lunch", pair, constraints=QueryConstraints(budget=15.0))
    with_outlier = await ranker.rank(
        "lunch",
        pair + [ProviderResult(title="Unrelated", snippet="", provider="c")],
        constraints=QueryConstraints(budget=15.0),
    )

    before = {r.result.title: r.score for r in alone}
    after = {r.result.title: r.score for r in with_outlier if r.result.title in before}
    assert after == before


@pytest.mark.parametrize("lead_offset,ad_wins", [(-0.01, False), (0.01, True)])
def test_the_relevance_lead_an_ad_needs_to_beat_the_penalty(lead_offset, ad_wins):
    """The sponsored penalty re-checked on the calibrated scale.

    An ad that is otherwise identical to an organic result outranks it only
    when its calibrated similarity is SPONSORED_PENALTY / W_SIMILARITY higher:
    0.40, or 40% of the backend's band. Before calibration that lead was
    measured in raw cosine and was wider than nomic-embed-text's whole band, so
    relevance alone could never overcome the penalty. If the weights or the
    penalty change, this break-even moves with them; make that a decision.
    """
    lead = SPONSORED_PENALTY / W_SIMILARITY + lead_offset
    axes = {"P1_price": 0.5, "P2_distance": 0.5, "P3_rating": 0.5}
    organic = _assemble_score(
        ProviderResult(title="o", snippet="", provider="a"),
        0.3, axes, 1, QueryIntent.GENERAL, "w",
    )
    ad = _assemble_score(
        ProviderResult(title="s", snippet="", provider="b", sponsored=True),
        0.3 + lead, axes, 1, QueryIntent.GENERAL, "w",
    )

    assert (ad.score > organic.score) is ad_wins


def test_breakdown_without_a_raw_value_reports_the_calibrated_one():
    """Callers that pass no raw similarity still get a complete breakdown."""
    axes = {"P1_price": 0.5, "P2_distance": 0.5, "P3_rating": 0.5}
    ranked = _assemble_score(
        ProviderResult(title="x", snippet="", provider="a"),
        0.6, axes, 1, QueryIntent.GENERAL, "w",
    )
    assert ranked.score_breakdown["similarity_raw"] == ranked.score_breakdown["similarity"] == 0.6
