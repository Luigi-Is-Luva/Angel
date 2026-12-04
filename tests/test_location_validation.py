"""Impossible coordinates must be treated as no location, on both transports.

Both the NLIP location submessage and REST /query's lat/lng used to accept any
number. NaN, infinity and out-of-range values (latitude 500) went on to Google
Places, which rejected them and failed that provider, and into the distance
maths. `true` got through too, because Python counts a bool as an int.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import angel_filter.server as server
from angel_filter.constraints import QueryConstraints
from angel_filter.orchestrator import OrchestratorResponse
from angel_filter.ranker import QueryIntent
from angel_filter.server import _valid_location


# --- The shared check ----------------------------------------------------------

@pytest.mark.parametrize("lat,lng", [
    (40.758, -73.9855),
    (90, 180),            # the edges are real places
    (-90.0, -180.0),
    (0, 0),               # a genuine 0 is not "missing"
])
def test_real_coordinates_pass_as_floats(lat, lng):
    got = _valid_location(lat, lng)
    assert got == (float(lat), float(lng))
    assert all(type(v) is float for v in got)


@pytest.mark.parametrize("lat,lng", [
    (float("nan"), -73.98),
    (40.7, float("inf")),
    (float("-inf"), 0.0),
    (500, -73.98),
    (90.0001, 0.0),
    (40.7, -180.5),
    (True, True),         # a bool is an int to Python, so it once passed as 1.0
    (40.7, False),
    ("40.7", "-73.98"),   # strings are the parser's job, not this check's
    (40.7, None),         # half a location is no location
    (None, None),
])
def test_impossible_coordinates_become_no_location(lat, lng):
    assert _valid_location(lat, lng) == (None, None)


# --- NLIP ------------------------------------------------------------------------

needs_nlip = pytest.mark.skipif(
    not server._NLIP_AVAILABLE, reason="NLIP libraries not available"
)


def _nlip_with_location(content: str):
    from nlip_sdk.nlip import NLIP_Factory

    m = NLIP_Factory.create_text("lunch nearby")
    m.add_location_gps(content, label="user_location")
    return m


@needs_nlip
@pytest.mark.parametrize("content", [
    '{"lat": NaN, "lng": -73.98}',          # json.loads accepts these literals
    '{"lat": 40.7, "lng": Infinity}',
    json.dumps({"lat": 500, "lng": -73.98}),
    json.dumps({"lat": 40.7, "lng": -200}),
    json.dumps({"lat": True, "lng": True}),
])
def test_nlip_location_rejects_impossible_values(content):
    assert server._extract_location(_nlip_with_location(content)) == (None, None)


@needs_nlip
def test_nlip_location_accepts_integer_coordinates():
    content = json.dumps({"lat": 40, "lng": -74})
    assert server._extract_location(_nlip_with_location(content)) == (40.0, -74.0)


# --- REST /query -----------------------------------------------------------------

class _Spy:
    providers: list = []

    def __init__(self) -> None:
        self.kwargs: dict = {}

    async def handle_query(self, user_query, **kwargs):
        self.kwargs = kwargs
        return OrchestratorResponse(
            ranked=[], providers_used=["mock"], providers_failed=[],
            intent=QueryIntent.GENERAL, constraints=QueryConstraints(),
        )


@pytest.fixture
def spy(monkeypatch):
    s = _Spy()
    monkeypatch.setattr(server, "ORCHESTRATOR", s)
    return s


def _post_raw(client: TestClient, body: str):
    # Raw text, because NaN and Infinity are not standard JSON and a JSON
    # encoder may refuse to write them. Python's parser, which FastAPI uses,
    # still reads them.
    return client.post("/query", content=body, headers={"content-type": "application/json"})


@pytest.mark.parametrize("coords", [
    '"lat": NaN, "lng": -73.98',
    '"lat": 40.7, "lng": -Infinity',
    '"lat": 500, "lng": -73.98',
    '"lat": true, "lng": true',
])
def test_rest_query_treats_impossible_coordinates_as_no_location(spy, coords):
    with TestClient(server.app) as client:
        resp = _post_raw(client, '{"query": "lunch", %s}' % coords)

    assert resp.status_code == 200, "a bad location must not fail the query"
    assert spy.kwargs["user_lat"] is None
    assert spy.kwargs["user_lng"] is None


def test_rest_query_passes_real_coordinates_through(spy):
    with TestClient(server.app) as client:
        resp = client.post("/query", json={"query": "lunch", "lat": 40.758, "lng": -73.9855})

    assert resp.status_code == 200
    assert (spy.kwargs["user_lat"], spy.kwargs["user_lng"]) == (40.758, -73.9855)


def test_rest_cache_key_ignores_impossible_coordinates(spy):
    """An invalid location must share the no-location cache entry.

    Otherwise every distinct bad value would be its own key and pay for its own
    fan-out, for results identical to sending no location at all.
    """
    calls = {"n": 0}
    original = spy.handle_query

    async def counting(user_query, **kwargs):
        calls["n"] += 1
        return await original(user_query, **kwargs)

    spy.handle_query = counting
    with TestClient(server.app) as client:
        client.post("/query", json={"query": "lunch"})
        _post_raw(client, '{"query": "lunch", "lat": NaN, "lng": NaN}')

    assert calls["n"] == 1, "the bad location missed the no-location cache entry"
