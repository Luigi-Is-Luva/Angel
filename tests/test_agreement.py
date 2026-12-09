"""Agreement counts independent witnesses, and "same place" means the same place.

The 0.15 agreement bonus used to treat every provider naming a place as
independent evidence. But OpenAI, Gemini, Ollama and WatsonX are LLMs with
overlapping training data and an identical prompt, so they name the same
famous places together whether or not those fit; correlated votes add little
(the Condorcet jury theorem). A grounded source (Google Places, Brave)
agreeing with an LLM now counts for more than LLMs agreeing with each other,
and each vote is weighted by where the provider ranked the place (reciprocal
rank fusion).

"Same place" was an exact title or an embedding of title + snippet. That
split "Joe's Pizza" from "Joe's Pizza (Broadway)" and merged namesakes miles
apart. It is now a name match (qualifiers stripped, Jaro-Winkler) plus a
geographic check.
"""

from __future__ import annotations

import importlib

import pytest

from angel_filter.constraints import QueryConstraints
from angel_filter.providers import (
    BraveProvider,
    GeminiProvider,
    GooglePlacesProvider,
    OllamaProvider,
    OpenAIProvider,
    WatsonXProvider,
)
from angel_filter.providers.base import ProviderResult
from angel_filter.ranker import (
    AGREEMENT_CAP,
    PROVIDER_KINDS,
    RRF_K,
    Ranker,
    _agreement,
    _agreement_factor,
    _jaro_winkler,
    _name_tokens,
    _names_match,
    _rank_weight,
    _resolve_entities,
)


def _r(title: str, provider: str, **kw) -> ProviderResult:
    return ProviderResult(title=title, snippet="lunch", provider=provider, **kw)


# --- Name matching -----------------------------------------------------------------

@pytest.mark.parametrize("a,b,expected", [
    ("martha", "marhta", 0.961),     # the textbook examples
    ("dwayne", "duane", 0.840),
    ("dixon", "dicksonx", 0.813),
])
def test_jaro_winkler_matches_the_reference_values(a, b, expected):
    assert _jaro_winkler(a, b) == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("title,tokens", [
    ("Joe's Pizza (Broadway)", ["joe", "pizza"]),
    ("Joe's Pizza - Greenwich Village - Yelp", ["joe", "pizza"]),
    ("JOE'S PIZZA, New York City", ["joe", "pizza"]),
    ("The Smith", ["smith"]),
    ("Joe & Pat's", ["joe", "and", "pat"]),
])
def test_names_are_normalised_with_qualifiers_stripped(title, tokens):
    assert _name_tokens(title) == tokens


def test_a_listicle_is_not_a_place():
    assert _name_tokens("THE 10 BEST Pizza Places in NYC - Tripadvisor") is None


@pytest.mark.parametrize("a,b", [
    ("Joe's Pizza", "Joe Pizza"),
    ("Joe's Pizza", "Joe's Pizza (Broadway)"),
    ("Joe's Pizza", "Joe's Pizza - Greenwich Village - Yelp"),
    ("Katz's Deli", "Katz's Delicatessen"),
    ("Shake Shack", "Shake Shack Madison Square Park"),
    ("Los Tacos No. 1", "Los Tacos No 1"),
])
def test_names_for_the_same_place_match(a, b):
    assert _names_match(_name_tokens(a), _name_tokens(b))


@pytest.mark.parametrize("a,b", [
    ("Joe's Pizza", "Prince Street Pizza"),   # sharing only a generic word
    ("Joe's Pizza", "Joe's Shanghai"),        # same first word, different place
    ("Joe's Pizza", "Tom's Pizza"),
    ("Los Tacos No. 1", "Los Tacos No. 2"),   # numbers tell them apart
    ("Joe's Pizza", "The 10 Best Pizza Places in NYC"),
])
def test_names_for_different_places_do_not_match(a, b):
    assert not _names_match(_name_tokens(a), _name_tokens(b))


# --- Resolving results into places -------------------------------------------------

def test_a_brave_page_and_an_llm_name_are_one_place():
    entities = _resolve_entities([
        _r("Joe's Pizza - Greenwich Village - Yelp", "brave"),
        _r("Joe's Pizza", "openai"),
    ])
    assert entities[0] == entities[1]


def test_namesakes_at_different_distances_are_different_places():
    entities = _resolve_entities([
        _r("Joe's Pizza", "google_places", distance=0.3),
        _r("Joe's Pizza", "brave", distance=4.0),
    ])
    assert entities[0] != entities[1]


def test_the_same_place_measured_twice_stays_one_place():
    entities = _resolve_entities([
        _r("Joe's Pizza", "google_places", distance=0.30),
        _r("Joe's Pizza (Carmine St)", "openai", distance=0.31),
    ])
    assert entities[0] == entities[1]


def test_a_vague_name_cannot_chain_two_places_together():
    """Each pair must match, not just each to a shared neighbour."""
    entities = _resolve_entities([
        _r("Shake Shack", "openai"),
        _r("Shake Shack Madison", "gemini"),
        _r("Shake Shack Brooklyn", "ollama"),
    ])
    assert entities[1] != entities[2]

    measured = _resolve_entities([
        _r("Joe's Pizza", "openai"),                         # no distance
        _r("Joe's Pizza", "google_places", distance=0.3),
        _r("Joe's Pizza", "brave", distance=4.0),
    ])
    assert measured[1] != measured[2], "the unmeasured copy joined two branches"


def test_one_provider_listing_two_names_means_two_places():
    entities = _resolve_entities([
        _r("Joe's Pizza", "openai"),
        _r("Joe's Pizza (Broadway)", "openai"),
    ])
    assert entities[0] != entities[1]


def test_a_listicle_never_joins_a_place():
    entities = _resolve_entities([
        _r("THE 10 BEST Pizza Places - Joe's Pizza", "brave"),
        _r("Joe's Pizza", "openai"),
    ])
    assert entities[0] != entities[1]


# --- Independence-aware agreement ----------------------------------------------------

def test_one_provider_is_not_agreement():
    assert _agreement_factor({"google_places": 1}) == 0.0
    assert _agreement_factor({"openai": 1}) == 0.0


def test_a_grounded_source_and_an_llm_outweigh_two_llms():
    grounded_and_llm = _agreement_factor({"google_places": 1, "openai": 1})
    two_llms = _agreement_factor({"openai": 1, "gemini": 1})

    assert grounded_and_llm == pytest.approx(1 / AGREEMENT_CAP)
    assert two_llms < grounded_and_llm


def test_every_llm_agreeing_still_counts_for_less_than_one_grounded_source():
    all_llms = _agreement_factor({p: 1 for p in ("openai", "gemini", "ollama", "watsonx")})
    assert all_llms < _agreement_factor({"brave": 1, "openai": 1})


def test_two_grounded_sources_are_independent_witnesses():
    assert _agreement_factor({"google_places": 1, "brave": 1}) == pytest.approx(1 / AGREEMENT_CAP)
    assert _agreement_factor({"google_places": 1, "brave": 1, "openai": 1}) == pytest.approx(1.0)


def test_agreement_is_capped_at_one():
    every = {p: 1 for p in PROVIDER_KINDS}
    assert _agreement_factor(every) == 1.0


def test_a_provider_not_in_the_table_counts_as_independent():
    assert _agreement_factor({"new_source": 1, "openai": 1}) == pytest.approx(1 / AGREEMENT_CAP)


# --- Reciprocal rank fusion -------------------------------------------------------------

def test_a_vote_weighs_one_over_k_plus_rank_scaled_to_the_top_answer():
    assert _rank_weight(1) == 1.0
    assert _rank_weight(10) == pytest.approx((RRF_K + 1) / (RRF_K + 10))
    assert _rank_weight(None) == 1.0, "a provider with no order votes as for its top answer"


def test_agreement_on_top_answers_beats_agreement_low_in_the_lists():
    top = _agreement_factor({"google_places": 1, "openai": 1})
    low = _agreement_factor({"google_places": 20, "openai": 20})
    assert top > low > 0


def test_a_provider_naming_a_place_twice_votes_once_at_its_better_rank():
    results = [
        _r("Joe's Pizza", "openai", rank=5),
        _r("Joe's Pizza", "openai", rank=1),
        _r("Joe's Pizza", "google_places", rank=1),
    ]
    agreement = _agreement(results, _resolve_entities(results))

    providers, factor = agreement[0]
    assert providers == 2
    assert factor == pytest.approx(_agreement_factor({"openai": 1, "google_places": 1}))


# --- Wiring and coverage -----------------------------------------------------------------

@pytest.mark.asyncio
async def test_keyword_path_counts_grounded_agreement_above_llm_agreement():
    """Wiring: the keyword loop uses the independence-aware agreement too."""
    ranker = Ranker()
    ranker._ollama_available = False
    ranker._openai_available = False

    ranked = await ranker.rank("lunch", [
        _r("Joe's Pizza", "google_places"),
        _r("Joe's Pizza", "openai"),
        _r("Prince Street Pizza", "gemini"),
        _r("Prince Street Pizza", "ollama"),
    ], constraints=QueryConstraints())

    by_title = {r.result.title: r for r in ranked}
    grounded, llms = by_title["Joe's Pizza"], by_title["Prince Street Pizza"]
    assert grounded.score_breakdown["consensus"] > llms.score_breakdown["consensus"]


@pytest.mark.asyncio
async def test_namesake_branches_are_both_listed():
    """Collapsing duplicates per place, two branches of a chain both survive."""
    ranker = Ranker()
    ranker._ollama_available = False
    ranker._openai_available = False

    ranked = await ranker.rank("coffee", [
        _r("Starbucks", "google_places", distance=0.2),
        _r("Starbucks", "google_places", distance=0.9),
    ], constraints=QueryConstraints())

    assert sorted(r.result.distance for r in ranked) == [0.2, 0.9]


@pytest.mark.parametrize("provider", [
    BraveProvider, GeminiProvider, GooglePlacesProvider,
    OllamaProvider, OpenAIProvider, WatsonXProvider,
])
def test_every_provider_has_a_kind(provider):
    """A provider missing here would count as an independent witness of its own."""
    assert provider.name in PROVIDER_KINDS


@pytest.mark.parametrize("module", [
    "openai_provider", "gemini", "ollama_provider", "watsonx",
])
def test_llm_providers_record_their_own_order(module):
    parse = importlib.import_module(f"angel_filter.providers.{module}")._parse_results
    results = parse({"candidates": [{"name": "A"}, {"name": "B"}, {"name": "C"}]}, 5)
    assert [r.rank for r in results] == [1, 2, 3]


def test_google_places_records_its_own_order():
    from angel_filter.providers.google_places import _parse_results

    data = {"places": [{"displayName": {"text": n}} for n in ("A", "B")]}
    assert [r.rank for r in _parse_results(data, 40.7, -74.0, 5)] == [1, 2]
