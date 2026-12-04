"""When every result breaks a hard limit, the reply must say so.

_apply_hard_constraints keeps every result when the filter would otherwise
remove them all, because showing the closest results beats showing nothing.
But the response then presented them exactly as if they had qualified: an
all-over-budget ranking looked like a list of things within budget. Now the
response carries `limits_unmet`, the NLIP text reply opens with a line saying
so, and the UI shows a notice.
"""

from __future__ import annotations

import pytest

import angel_filter.server as server
from angel_filter.constraints import QueryConstraints
from angel_filter.orchestrator import Orchestrator, OrchestratorResponse
from angel_filter.providers.base import BaseProvider, ProviderResult
from angel_filter.ranker import QueryIntent, RankedResult, limits_unmet


def _r(title: str, **kw) -> ProviderResult:
    return ProviderResult(title=title, snippet="lunch", provider="p", **kw)


# --- The check ---------------------------------------------------------------------

def test_every_result_over_budget_is_unmet():
    c = QueryConstraints(budget=10.0)
    assert limits_unmet([_r("a", price=20.0), _r("b", price=30.0)], c)


def test_one_qualifying_result_means_the_limits_were_met():
    c = QueryConstraints(budget=10.0)
    assert not limits_unmet([_r("a", price=20.0), _r("b", price=9.0)], c)


def test_results_breaking_different_limits_are_still_unmet():
    c = QueryConstraints(budget=10.0, min_rating=4.5)
    assert limits_unmet([_r("a", price=20.0, rating=4.9), _r("b", price=8.0, rating=3.0)], c)


def test_missing_data_is_not_a_violation():
    """The filter lets an undisclosed price through, so that result qualified."""
    c = QueryConstraints(budget=10.0)
    assert not limits_unmet([_r("a", price=20.0), _r("b")], c)


def test_the_check_uses_the_filters_margins():
    """Up to 25% over budget and 0.5★ under the minimum still passes the filter."""
    c = QueryConstraints(budget=10.0, min_rating=4.0)
    assert not limits_unmet([_r("a", price=12.5, rating=3.5)], c)
    assert limits_unmet([_r("a", price=12.51)], c)
    assert limits_unmet([_r("a", rating=3.4)], c)


def test_no_limits_or_no_results_is_not_unmet():
    assert not limits_unmet([_r("a", price=99.0, rating=1.0)], QueryConstraints())
    assert not limits_unmet([], QueryConstraints(budget=10.0))


# --- Through the orchestrator -------------------------------------------------------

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
    orch = _orchestrator(("Steak House", 60.0), ("Sushi Bar", 45.0))
    response = await orch.handle_query("lunch under $15")

    assert response.constraints.budget == 15.0
    assert response.limits_unmet
    assert len(response.ranked) == 2, "the closest results must still be shown"


@pytest.mark.asyncio
async def test_response_is_not_flagged_when_something_qualified():
    orch = _orchestrator(("Steak House", 60.0), ("Taco Cart", 9.0))
    response = await orch.handle_query("lunch under $15")

    assert not response.limits_unmet
    assert [r.result.title for r in response.ranked] == ["Taco Cart"]


# --- In the reply -------------------------------------------------------------------

def _response(unmet: bool, **constraints) -> OrchestratorResponse:
    ranked = [RankedResult(
        result=_r("Steak House", price=60.0), score=0.4, rationale="why",
        axis_scores={}, consensus_count=1,
    )]
    return OrchestratorResponse(
        ranked=ranked, providers_used=["p"], providers_failed=[],
        intent=QueryIntent.PRICE, constraints=QueryConstraints(**constraints),
        limits_unmet=unmet,
    )


def test_payload_carries_the_flag():
    assert server._serialize_response(_response(True, budget=15.0))["limits_unmet"] is True
    assert server._serialize_response(_response(False))["limits_unmet"] is False


def test_text_reply_opens_by_saying_nothing_met_the_limits():
    payload = server._serialize_response(_response(True, budget=15.0, min_rating=4.0))
    first_line = server._format_reply_from_payload(payload).splitlines()[0]
    assert first_line == (
        "Nothing met your limits (budget $15.00, minimum rating 4.0★); "
        "these are the closest results."
    )


def test_text_reply_is_unchanged_when_the_limits_were_met():
    payload = server._serialize_response(_response(False, budget=15.0))
    assert "Nothing met" not in server._format_reply_from_payload(payload)


def test_a_payload_cached_before_the_flag_existed_reads_as_met():
    payload = server._serialize_response(_response(False, budget=15.0))
    del payload["limits_unmet"]
    assert "Nothing met" not in server._format_reply_from_payload(payload)


@pytest.mark.skipif(not server._NLIP_AVAILABLE, reason="NLIP libraries not available")
@pytest.mark.asyncio
async def test_nlip_reply_says_so_fresh_and_from_cache(monkeypatch):
    """The note must survive the cache: a repeat of the query is served the payload."""
    from nlip_sdk.nlip import NLIP_Factory

    class _Spy:
        async def handle_query(self, user_query, **kw):
            return _response(True, budget=15.0)

    monkeypatch.setattr(server, "ORCHESTRATOR", _Spy())
    session = server.AngelFilterSession()

    fresh = await session.execute(NLIP_Factory.create_text("lunch under $15"))
    cached = await session.execute(NLIP_Factory.create_text("lunch under $15"))

    for reply in (fresh, cached):
        assert reply.content.startswith("Nothing met your limits (budget $15.00)")
