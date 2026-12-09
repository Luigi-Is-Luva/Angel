"""The budget and minimum rating are scored by degrees, not filtered.

A result more than 25% over budget or 0.5★ under the minimum used to be
dropped outright, one short of that was untouched, and when everything failed
the filter kept everything without saying so. $15.50 on a "$15" query was
treated like $18, and $19 like $40.

Each limit is now a satisfaction function, 1 within the limit and falling
linearly to 0 at the old cutoff. It scales the score, each result lists the
limits it broke, and the response says when nothing met them all.
"""

from __future__ import annotations

import math

import pytest

import angel_filter.server as server
from angel_filter.constraints import QueryConstraints
from angel_filter.orchestrator import Orchestrator, OrchestratorResponse
from angel_filter.providers.base import BaseProvider, ProviderResult
from angel_filter.ranker import (
    LIMITS_FLOOR,
    SIMILARITY_BOUNDS,
    SPONSORED_PENALTY,
    QueryIntent,
    Ranker,
    RankedResult,
    _assemble_score,
    _limit_satisfaction,
    no_exact_match,
)
from tests.test_ranker_embeddings import StubRanker

BUDGET = QueryConstraints(budget=15.0)
AXES = {"P1_price": 0.5, "P2_distance": 0.5, "P3_rating": 0.5}


def _r(title: str = "lunch spot", **kw) -> ProviderResult:
    return ProviderResult(title=title, snippet="lunch", provider=kw.pop("provider", "p"), **kw)


def _spec_price_utility(price: float, budget: float) -> float:
    """The formula as specified: 1 within budget, 0 at 25% over."""
    return 1.0 if price <= budget else max(0.0, 1.0 - (price - budget) / (0.25 * budget))


# --- The satisfaction functions --------------------------------------------------

@pytest.mark.parametrize("price", [9.0, 15.0, 15.5, 16.875, 18.0, 18.75, 40.0])
def test_price_satisfaction_follows_the_formula(price):
    satisfaction, _ = _limit_satisfaction(_r(price=price), BUDGET)
    assert satisfaction == pytest.approx(_spec_price_utility(price, 15.0))


def test_price_satisfaction_reaches_zero_at_the_old_cutoff():
    assert _limit_satisfaction(_r(price=18.74), BUDGET)[0] > 0
    assert _limit_satisfaction(_r(price=18.75), BUDGET)[0] == pytest.approx(0.0)


@pytest.mark.parametrize("rating,expected", [(4.6, 1.0), (4.0, 1.0), (3.75, 0.5), (3.5, 0.0), (2.0, 0.0)])
def test_rating_satisfaction_falls_over_half_a_star(rating, expected):
    satisfaction, _ = _limit_satisfaction(_r(rating=rating), QueryConstraints(min_rating=4.0))
    assert satisfaction == pytest.approx(expected)


def test_breaking_both_limits_costs_more_than_breaking_one():
    c = QueryConstraints(budget=15.0, min_rating=4.0)
    satisfaction, violations = _limit_satisfaction(_r(price=16.875, rating=3.75), c)
    assert satisfaction == pytest.approx(0.25)
    assert len(violations) == 2


def test_violations_say_how_far_over():
    c = QueryConstraints(budget=15.0, min_rating=4.0)
    assert _limit_satisfaction(_r(price=17.5), c)[1] == ["$2.50 over budget"]
    assert _limit_satisfaction(_r(rating=3.7), c)[1] == ["0.3★ under minimum"]


def test_missing_data_breaks_no_limit():
    c = QueryConstraints(budget=15.0, min_rating=4.0)
    assert _limit_satisfaction(_r(), c) == (1.0, [])


def test_distance_is_not_a_limit():
    """"nearby" sets a 1-mile max_distance the user never typed."""
    c = QueryConstraints(max_distance=1.0)
    assert _limit_satisfaction(_r(distance=5.0), c) == (1.0, [])


def test_a_zero_budget_does_not_divide_by_zero():
    satisfaction, violations = _limit_satisfaction(_r(price=0.1), QueryConstraints(budget=0.0))
    assert math.isfinite(satisfaction) and violations == ["$0.10 over budget"]


# --- In the score ----------------------------------------------------------------------

def test_within_the_limits_the_score_is_untouched():
    qualifying = _r(price=12.0)
    with_limits = _assemble_score(qualifying, 0.6, AXES, 1, QueryIntent.GENERAL, "w", constraints=BUDGET)
    without = _assemble_score(qualifying, 0.6, AXES, 1, QueryIntent.GENERAL, "w")

    assert with_limits.score == without.score
    assert with_limits.score_breakdown["limits_multiplier"] == 1.0
    assert with_limits.score_breakdown["limits_reduction"] == 0.0
    assert with_limits.violations == []


def test_the_multiplier_runs_from_the_floor_to_one():
    halfway = _assemble_score(_r(price=16.875), 0.6, AXES, 1, QueryIntent.GENERAL, "w", constraints=BUDGET)
    past = _assemble_score(_r(price=40.0), 0.6, AXES, 1, QueryIntent.GENERAL, "w", constraints=BUDGET)

    assert halfway.score_breakdown["limits_multiplier"] == pytest.approx(LIMITS_FLOOR + (1 - LIMITS_FLOOR) * 0.5)
    assert past.score_breakdown["limits_multiplier"] == pytest.approx(LIMITS_FLOOR)


@pytest.mark.parametrize("sponsored", [False, True])
def test_breakdown_adds_up_with_the_limits_reduction(sponsored):
    ranked = _assemble_score(
        _r(price=17.0, sponsored=sponsored), 0.7, AXES, 2, QueryIntent.PRICE, "w", constraints=BUDGET,
    )
    b = ranked.score_breakdown
    total = (b["similarity_weighted"] + b["axis_weighted"] + b["consensus_weighted"]
             - b["limits_reduction"] - b["sponsored_penalty"])
    assert total == pytest.approx(ranked.score, abs=0.001)


def test_the_sponsored_penalty_still_applies_in_full_over_a_limit():
    organic = _assemble_score(_r(price=17.0), 0.7, AXES, 1, QueryIntent.GENERAL, "w", constraints=BUDGET)
    ad = _assemble_score(_r(price=17.0, sponsored=True), 0.7, AXES, 1, QueryIntent.GENERAL, "w", constraints=BUDGET)
    assert organic.score - ad.score == pytest.approx(SPONSORED_PENALTY, abs=1e-4)


# --- In the ranking -------------------------------------------------------------------

def _keyword_ranker() -> Ranker:
    ranker = Ranker()
    ranker._ollama_available = False
    ranker._openai_available = False
    return ranker


def _prices(ranked: list[RankedResult]) -> list[float | None]:
    return [r.result.price for r in ranked]


@pytest.mark.asyncio
async def test_nothing_is_dropped_any_more():
    ranked = await _keyword_ranker().rank(
        "lunch", [_r("lunch spot a", price=40.0), _r("lunch spot b", price=12.0)], constraints=BUDGET,
    )
    assert _prices(ranked) == [12.0, 40.0]
    assert ranked[1].violations == ["$25.00 over budget"]


@pytest.mark.asyncio
async def test_a_little_over_budget_costs_a_little_and_far_over_costs_a_lot():
    """The motivating case: $15.50 on a "$15" query is not $40."""
    ranked = await _keyword_ranker().rank(
        "lunch",
        [_r("lunch spot a", price=40.0), _r("lunch spot b", price=15.5), _r("lunch spot c", price=15.0)],
        constraints=BUDGET,
    )
    scores = {r.result.price: r.score for r in ranked}

    assert _prices(ranked) == [15.0, 15.5, 40.0]
    assert scores[15.0] - scores[15.5] < scores[15.5] - scores[40.0]


@pytest.mark.asyncio
async def test_far_over_budget_ranks_below_a_qualifier_with_a_worse_text_match():
    """Why the limits scale the whole score, not just the 35% axis term.

    Scaling only the axis term would leave the steakhouse 0.50 from its text
    match alone, above the taco cart's whole score.
    """
    low, high = SIMILARITY_BOUNDS["ollama"]

    def unit(cosine):
        return [cosine, math.sqrt(1.0 - cosine * cosine)]

    ranker = StubRanker({
        "lunch": [1.0, 0.0],
        "Steak House": unit(high),                       # calibrated similarity 1.0
        "Taco Cart": unit(low + 0.25 * (high - low)),    # calibrated similarity 0.25
    })
    ranked = await ranker.rank(
        "lunch",
        [_r("Steak House", price=40.0, provider="a"), _r("Taco Cart", price=12.0, provider="a")],
        constraints=BUDGET,
    )

    assert [r.result.title for r in ranked] == ["Taco Cart", "Steak House"]
    assert ranked[1].violations == ["$25.00 over budget"], "the embedding path must apply limits too"


@pytest.mark.asyncio
async def test_past_the_tolerance_the_closest_still_comes_first():
    """When nothing qualifies, results keep an order among themselves."""
    ranked = await _keyword_ranker().rank(
        "lunch", [_r("lunch spot a", price=40.0), _r("lunch spot b", price=20.0)], constraints=BUDGET,
    )
    assert _prices(ranked) == [20.0, 40.0]
    assert ranked[0].score > ranked[1].score > 0


# --- "Nothing met all your limits" --------------------------------------------------

def test_every_result_over_a_limit_is_no_exact_match():
    assert no_exact_match([_r(price=15.5), _r(price=40.0)], BUDGET), \
        "even slightly over budget is not an exact match"


def test_one_qualifying_result_is_an_exact_match():
    assert not no_exact_match([_r(price=40.0), _r(price=15.0)], BUDGET)


def test_a_result_with_no_data_counts_as_meeting_the_limits():
    assert not no_exact_match([_r(price=40.0), _r()], BUDGET)


def test_no_limits_or_no_results_is_not_flagged():
    assert not no_exact_match([_r(price=99.0, rating=1.0)], QueryConstraints())
    assert not no_exact_match([], BUDGET)


def _orchestrator(*venues: tuple[str, float]) -> Orchestrator:
    class Canned(BaseProvider):
        name = "canned"

        async def query(self, user_query, max_results=10, constraints=None):
            return [
                ProviderResult(title=t, snippet="lunch", provider="canned", price=p)
                for t, p in venues
            ]

    orch = Orchestrator([Canned()])
    orch.ranker._ollama_available = False
    orch.ranker._openai_available = False
    return orch


@pytest.mark.asyncio
async def test_response_flags_a_ranking_where_nothing_qualified():
    response = await _orchestrator(("Steak House", 60.0), ("Sushi Bar", 45.0)).handle_query("lunch under $15")

    assert response.constraints.budget == 15.0
    assert response.no_exact_match
    assert len(response.ranked) == 2, "the closest matches must still be shown"


@pytest.mark.asyncio
async def test_response_lists_violators_below_a_qualifier_without_the_flag():
    response = await _orchestrator(("Steak House", 60.0), ("Taco Cart", 9.0)).handle_query("lunch under $15")

    assert not response.no_exact_match
    assert [r.result.title for r in response.ranked] == ["Taco Cart", "Steak House"]


# --- In the payload and the reply -------------------------------------------------------

def _response(no_match: bool, **constraints) -> OrchestratorResponse:
    c = QueryConstraints(**constraints)
    ranked = [
        _assemble_score(_r("Steak House", price=60.0), 0.6, AXES, 1, QueryIntent.PRICE, "why", constraints=c),
        _assemble_score(_r("Taco Cart", price=9.0), 0.6, AXES, 1, QueryIntent.PRICE, "why", constraints=c),
    ]
    return OrchestratorResponse(
        ranked=ranked, providers_used=["p"], providers_failed=[],
        intent=QueryIntent.PRICE, constraints=c, no_exact_match=no_match,
    )


def test_payload_says_which_results_met_the_limits():
    payload = server._serialize_response(_response(False, budget=15.0))
    steak, taco = payload["results"]

    assert payload["no_exact_match"] is False
    assert steak["constraints_met"] is False and steak["violations"] == ["$45.00 over budget"]
    assert taco["constraints_met"] is True and taco["violations"] == []


def test_text_reply_opens_with_the_banner_and_tags_violations():
    payload = server._serialize_response(_response(True, budget=15.0, min_rating=4.0))
    lines = server._format_reply_from_payload(payload).splitlines()

    assert lines[0] == (
        "Nothing met all your limits (budget $15.00, minimum rating 4.0★); closest matches shown."
    )
    assert "Steak House [$45.00 over budget]" in "\n".join(lines)


def test_text_reply_has_no_banner_when_something_qualified():
    payload = server._serialize_response(_response(False, budget=15.0))
    assert "Nothing met" not in server._format_reply_from_payload(payload)


def test_a_payload_cached_before_the_flag_existed_reads_as_matched():
    payload = server._serialize_response(_response(False, budget=15.0))
    del payload["no_exact_match"]
    assert "Nothing met" not in server._format_reply_from_payload(payload)


@pytest.mark.skipif(not server._NLIP_AVAILABLE, reason="NLIP libraries not available")
@pytest.mark.asyncio
async def test_nlip_reply_says_so_fresh_and_from_cache(monkeypatch):
    """The banner must survive the cache: a repeat of the query is served the payload."""
    from nlip_sdk.nlip import NLIP_Factory

    class _Spy:
        async def handle_query(self, user_query, **kw):
            return _response(True, budget=15.0)

    monkeypatch.setattr(server, "ORCHESTRATOR", _Spy())
    session = server.AngelFilterSession()

    fresh = await session.execute(NLIP_Factory.create_text("lunch under $15"))
    cached = await session.execute(NLIP_Factory.create_text("lunch under $15"))

    for reply in (fresh, cached):
        assert reply.content.startswith("Nothing met all your limits (budget $15.00)")
