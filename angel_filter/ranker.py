"""Ranker — the brain of the Angel Filter.

Scoring has five layers, applied in order:

  1. Semantic similarity — cosine similarity between the user preference
     embedding and the result text (via Ollama). Falls back to keyword
     overlap when Ollama is offline. Each backend's raw value is calibrated
     onto 0-1 with fixed bounds (SIMILARITY_BOUNDS) so it is on the same
     scale as the other terms.

  2. Real-gap axis scoring — compute actual deltas between the candidate's
     structured fields and the user's extracted constraints:
       P1 price_gap    = candidate.price    - budget       (negative = under budget)
       P2 distance_gap = candidate.distance - max_distance (negative = closer)
       P3 rating_gap   = min_rating         - candidate.rating (negative = meets threshold)
     Gaps are normalised to 0-1 and weighted by the detected intent axis.

  3. Agreement — results are first resolved into real-world places, by name
     (Jaro-Winkler on normalised names, qualifiers like "(Broadway)"
     stripped) and by distance (one place is one distance from the user). A
     place several providers name earns a bonus that counts independent
     witnesses: grounded sources outweigh LLMs repeating each other, and
     higher-ranked votes count more (reciprocal rank fusion). Capped.

  4. Limits — the user's budget and minimum rating are satisfaction
     functions, 1 within the limit and falling to 0 at the tolerance. They
     scale the score instead of filtering, so a result just over budget is
     demoted a little and one far over it sinks below the qualifying ones.

  5. Sponsored penalty — explicit deduction for any ad-flagged result.

Final score:
    base  = (W_SIMILARITY * similarity)     # similarity  in 0-1 (calibrated)
            + (W_AXIS      * axis_score)    # axis_score  in 0-1
            + (W_CONSENSUS * agreement)     # agreement   in 0-1
    score = base * limits_multiplier        # LIMITS_FLOOR-1, 1 within limits
            - (SPONSORED_PENALTY if sponsored)

Every term is weight x (value in 0-1), and the three weights sum to 1.0, so
an unsponsored result scores in 0-1. Keep that invariant when tuning: folding
a weight into its own term double-applies it and silently shrinks the signal.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from dataclasses import dataclass, field
from enum import Enum

from angel_filter.constraints import QueryConstraints
from angel_filter.geocode import _GENERIC_WORDS, looks_like_a_venue
from angel_filter.providers.base import ProviderResult

logger = logging.getLogger(__name__)

# --- Tunable weights ----------------------------------------------------------
# Weights sum to 1.0 across the three scoring components so no single
# signal can dominate. Adjust these to shift ranking behaviour.
W_SIMILARITY: float  = 0.50   # semantic similarity contribution
W_AXIS: float        = 0.35   # axis score contribution (split across all 3 axes)
W_CONSENSUS: float   = 0.15   # consensus contribution (capped)

SPONSORED_PENALTY: float = 0.20   # raised — ads should be clearly demoted
DEFAULT_EMBED_MODEL: str = "nomic-embed-text"

# --- Agreement between providers ----------------------------------------------
# Providers naming the same place is evidence only as far as they are
# independent witnesses (the Condorcet jury theorem: correlated votes add
# little). The grounded providers look places up in separate real indexes. The
# LLMs share much of their training data and all get an identical prompt, so
# they name the same famous places together whether or not those fit.
# A provider missing from this table counts as a kind of its own.
PROVIDER_KINDS: dict[str, str] = {
    "google_places": "grounded",
    "brave":         "grounded",
    "openai":        "llm",
    "gemini":        "llm",
    "ollama":        "llm",
    "watsonx":       "llm",
}
# The first vote of each kind for a place is one independent witness; a
# further vote of the same kind adds this much. Places and Brave are different
# indexes, so a second grounded vote is still a full witness; a second LLM
# adds a quarter of one. A grounded source agreeing with an LLM (2 witnesses)
# therefore outweighs two LLMs (1.25), or even all four (1.75).
REPEAT_VOTE_WEIGHTS: dict[str, float] = {"grounded": 1.0, "llm": 0.25}
AGREEMENT_CAP: float = 2.0   # witnesses beyond the first that earn the full W_CONSENSUS
RRF_K: int = 60              # reciprocal rank fusion: a vote at rank r weighs (k+1)/(k+r)

# --- Entity resolution ---------------------------------------------------------
NAME_MATCH_THRESHOLD: float = 0.90   # Jaro-Winkler between normalised names
SAME_PLACE_MILES: float = 0.10       # two measured distances further apart are two places

# --- Similarity calibration ---------------------------------------------------
# A term's real influence on the ranking is its weight times its spread across
# the candidates. Raw similarity sits in a narrow band that depends on the
# backend (nomic-embed-text cosines for one query cluster around 0.55-0.75), so
# 0.50 x raw similarity moved the ranking far less than 0.35 x an axis score
# spanning 0-1, and the stated weights misled. Each backend's raw value is
# mapped from (low, high) onto 0-1, clamped, before it is weighted.
#
# The bounds belong to the model, not the query: they should be the 5th and
# 95th percentiles of raw similarity over real searches, measured with
# scripts/calibrate_similarity.py. Re-measure whenever an embedding model
# changes. PROVISIONAL: these are estimates from each model's typical range,
# not yet measured on this project's searches. See docs/DESIGN.md §2.
SIMILARITY_BOUNDS: dict[str, tuple[float, float]] = {
    "ollama":  (0.40, 0.80),   # DEFAULT_EMBED_MODEL cosine
    "openai":  (0.15, 0.60),   # OPENAI_EMBED_MODEL cosine
    "keyword": (0.00, 0.60),   # share of query terms found in the result
}

# --- Limits as satisfaction functions -----------------------------------------
# The budget and minimum rating used to be a cliff: a result more than 25% over
# budget or 0.5★ under the minimum was dropped, and one short of that was not
# touched, so $15.50 and $18 on a "$15" query were treated alike, and so were
# $19 and $40. Each limit is now satisfied by degrees (_limit_satisfaction):
# fully within it, falling linearly to zero at the old cutoff.
BUDGET_TOLERANCE: float = 0.25   # share of the budget at which satisfaction hits 0
RATING_TOLERANCE: float = 0.5    # stars under the minimum at which it hits 0
# The share of its score a result keeps at zero satisfaction. Not 0, so results
# past the tolerance still rank among themselves (they are the closest matches
# when nothing qualifies); small, so they rank below almost anything within the
# limits, as the filter they replace guaranteed.
LIMITS_FLOOR: float = 0.10


# --- Query intent -------------------------------------------------------------

class QueryIntent(str, Enum):
    PRICE    = "price"
    DISTANCE = "distance"
    RATING   = "rating"
    GENERAL  = "general"


_PRICE_KEYWORDS    = {"price", "cheap", "cheapest", "cost", "budget", "affordable",
                      "inexpensive", "low", "deal", "discount", "free", "save"}
_DISTANCE_KEYWORDS = {"near", "nearest", "close", "closest", "nearby", "distance",
                      "walking", "local", "around", "location", "convenient"}
_RATING_KEYWORDS   = {"best", "top", "rated", "rating", "review", "reviews",
                      "trusted", "quality", "popular", "recommended", "highest"}


def detect_intent(query: str) -> QueryIntent:
    tokens        = {t.lower().strip(".,!?;:'\"") for t in query.split()}
    price_hits    = len(tokens & _PRICE_KEYWORDS)
    distance_hits = len(tokens & _DISTANCE_KEYWORDS)
    rating_hits   = len(tokens & _RATING_KEYWORDS)
    best = max(price_hits, distance_hits, rating_hits)
    if best == 0:
        return QueryIntent.GENERAL
    if price_hits == best:
        return QueryIntent.PRICE
    if distance_hits == best:
        return QueryIntent.DISTANCE
    return QueryIntent.RATING


# --- Result dataclass ---------------------------------------------------------

@dataclass
class RankedResult:
    result: ProviderResult
    score: float
    rationale: str
    axis_scores: dict[str, float] = field(default_factory=dict)
    consensus_count: int = 0
    # Which axes the provider actually supplied data for. axis_scores stores a
    # neutral 0.5 placeholder for the others, so without this a consumer cannot
    # tell "measured as mediocre" from "never disclosed" — the distinction the
    # whole missing-data policy rests on. Scoring already computes this; carrying
    # it on the result lets the UI and API consumers see it too.
    axis_scored: dict[str, bool] = field(default_factory=dict)
    # The four scoring terms behind `score`, each already multiplied by its
    # weight. _assemble_score computes all of them and previously threw them
    # away, leaving the UI with a bare 0.82 and no way to show what drove it —
    # including the sponsored penalty, which is the project's whole thesis.
    score_breakdown: dict[str, float] = field(default_factory=dict)
    # The user's limits this result breaks, in words ("$2.50 over budget").
    # Empty when it breaks none, including when it gave no data for a limit:
    # missing data is not a violation.
    violations: list[str] = field(default_factory=list)


# --- Ranker -------------------------------------------------------------------

OPENAI_EMBED_MODEL = "text-embedding-3-small"

# The ollama client's default is no timeout at all, so a stalled Ollama would
# hang every search indefinitely.
OLLAMA_EMBED_TIMEOUT = 30.0

# How long a failed availability probe is trusted before probing again, so a
# backend that comes up after the server does is picked up without a restart.
BACKEND_RECHECK_SECONDS = 60.0


class Ranker:
    def __init__(self, embed_model: str = DEFAULT_EMBED_MODEL):
        self.embed_model = embed_model
        # True / False / None (unknown). Tests set these directly to pin a
        # backend; a value set that way is never re-probed (see _known).
        self._ollama_available: bool | None = None
        self._openai_available: bool | None = None
        # When the probe that produced a False ran; None means it was set by
        # hand, not probed.
        self._ollama_checked_at: float | None = None
        self._openai_checked_at: float | None = None
        self._ollama_client = None  # lazily-created ollama.AsyncClient

    def _ollama(self):
        """Return a cached ollama.AsyncClient, importing lazily.

        Using the async client (not the module-level sync `ollama.embeddings`)
        is what keeps the embedding calls off the event-loop thread. The sync
        functions block until the model responds, which would freeze the whole
        FastAPI server for every other request in flight — see the note in
        _embed_all_ollama. Subclasses that stub embeddings never call this.
        """
        if self._ollama_client is None:
            import ollama
            import os
            # Same server the Ollama provider uses. None lets the library fall
            # back to OLLAMA_HOST, then localhost:11434.
            self._ollama_client = ollama.AsyncClient(
                host=os.getenv("OLLAMA_URL") or None, timeout=OLLAMA_EMBED_TIMEOUT,
            )
        return self._ollama_client

    async def rank(
        self,
        user_preference: str,
        results: list[ProviderResult],
        top_k: int = 5,
        intent: QueryIntent = QueryIntent.GENERAL,
        constraints: QueryConstraints | None = None,
    ) -> list[RankedResult]:
        if not results:
            return []

        constraints = constraints or QueryConstraints()
        # Which real-world place each result is. Agreement counts providers per
        # place, and duplicates are collapsed per place, so both need it.
        entities = _resolve_entities(results)
        agreement = _agreement(results, entities)

        scored: list[RankedResult] | None = None
        backend = None
        if await self._has_ollama():
            backend = "ollama"
        elif await self._has_openai():
            backend = "openai"

        if backend is not None:
            logger.info(
                "Embedding backend: %s (%s)", backend,
                self.embed_model if backend == "ollama" else OPENAI_EMBED_MODEL,
            )
            try:
                embed_all = (
                    self._embed_all_ollama if backend == "ollama" else self._embed_all_openai
                )
                embeddings = await embed_all(results)
                scored     = await self._score_with_embeddings(
                    user_preference, results, intent, constraints, agreement,
                    embeddings, backend=backend,
                )
            except Exception as exc:
                # The providers have already been paid for by now, so a
                # backend that went away since the probe must cost this search
                # some quality, never the whole answer. Forget the probe so the
                # next search checks again instead of trusting a stale True.
                logger.warning(
                    "Embedding via %s failed (%s); keyword scoring for this search.",
                    backend, exc,
                )
                self._forget_backend(backend)

        if scored is None:
            if backend is None:
                logger.warning("No embedding backend available — using keyword-overlap fallback.")
            scored = _score_with_keywords(
                user_preference, results, intent, constraints, agreement
            )

        return _collapse_duplicates(scored, entities)[:top_k]

    # -- private ---------------------------------------------------------------

    @staticmethod
    def _known(available: bool | None, checked_at: float | None) -> bool:
        """Can a stored availability answer be used without probing again?

        True is kept until a real call fails (see _forget_backend). False from
        a probe expires after BACKEND_RECHECK_SECONDS. False set by hand
        (checked_at None) never expires, which is how tests pin keyword mode.
        """
        if available is None:
            return False
        if available or checked_at is None:
            return True
        return time.monotonic() - checked_at < BACKEND_RECHECK_SECONDS

    def _forget_backend(self, backend: str) -> None:
        if backend == "ollama":
            self._ollama_available = None
        else:
            self._openai_available = None

    async def _has_ollama(self) -> bool:
        if self._known(self._ollama_available, self._ollama_checked_at):
            return self._ollama_available
        try:
            await self._ollama().embeddings(model=self.embed_model, prompt="ping")
            self._ollama_available = True
        except Exception as exc:
            logger.info("Ollama probe failed: %s", exc)
            self._ollama_available = False
        self._ollama_checked_at = time.monotonic()
        return self._ollama_available

    async def _has_openai(self) -> bool:
        if self._known(self._openai_available, self._openai_checked_at):
            return self._openai_available
        import os
        if not os.getenv("OPENAI_API_KEY"):
            self._openai_available = False
            self._openai_checked_at = time.monotonic()
            return False
        try:
            await self._openai_embed("ping")
            self._openai_available = True
        except Exception as exc:
            logger.info("OpenAI embedding probe failed: %s", exc)
            self._openai_available = False
        self._openai_checked_at = time.monotonic()
        return self._openai_available

    async def _openai_embed(self, text: str) -> list[float]:
        import httpx, os
        api_key = os.getenv("OPENAI_API_KEY")
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                "https://api.openai.com/v1/embeddings",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": OPENAI_EMBED_MODEL, "input": text},
            )
            resp.raise_for_status()
            return resp.json()["data"][0]["embedding"]

    async def _embed_all_ollama(
        self, results: list[ProviderResult]
    ) -> dict[int, list[float]]:
        """Embed every result concurrently via the async Ollama client.

        Two properties matter here:
          - async client: each call awaits on the network instead of blocking
            the event-loop thread, so other requests keep being served while
            Ollama is thinking.
          - gather: the calls run concurrently rather than one-after-another.
            Ollama has no batch-embeddings endpoint (unlike OpenAI, see
            _embed_all_openai), so N results was N sequential round-trips;
            gather collapses that to roughly one round-trip of wall time.
        """
        client = self._ollama()
        texts = [f"{r.title}. {r.snippet}" for r in results]
        responses = await asyncio.gather(
            *(client.embeddings(model=self.embed_model, prompt=t) for t in texts)
        )
        return {i: resp["embedding"] for i, resp in enumerate(responses)}

    async def _embed_all_openai(
        self, results: list[ProviderResult]
    ) -> dict[int, list[float]]:
        import httpx, os
        # Batch all texts in a single API call — much faster than one call per result
        texts = [f"{r.title}. {r.snippet}" for r in results]
        api_key = os.getenv("OPENAI_API_KEY")
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                "https://api.openai.com/v1/embeddings",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": OPENAI_EMBED_MODEL, "input": texts},
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            # API returns embeddings in the same order as input
            return {i: item["embedding"] for i, item in enumerate(data)}

    async def _embed_query(self, text: str, backend: str = "ollama") -> list[float]:
        """Embed the user's preference text with whichever backend is active.

        Split out from _score_with_embeddings so tests can stub the embedding
        source without reaching into scoring logic. See StubRanker in
        tests/test_ranker_embeddings.py.
        """
        if backend == "ollama":
            resp = await self._ollama().embeddings(model=self.embed_model, prompt=text)
            return resp["embedding"]
        return await self._openai_embed(text)

    async def _score_with_embeddings(
        self,
        user_preference: str,
        results: list[ProviderResult],
        intent: QueryIntent,
        constraints: QueryConstraints,
        agreement: list[tuple[int, float]],
        embeddings: dict[int, list[float]],
        backend: str = "ollama",
    ) -> list[RankedResult]:
        pref_vec = await self._embed_query(user_preference, backend)

        scored: list[RankedResult] = []
        for i, r in enumerate(results):
            raw = _cosine(pref_vec, embeddings[i])
            similarity = _calibrate_similarity(raw, backend)
            axis_scores = _compute_gap_scores(r, constraints)
            c_count, c_factor = agreement[i]
            rationale = _explain(
                similarity, axis_scores, intent, c_count, constraints, r.sponsored
            )
            scored.append(_assemble_score(
                r, similarity, axis_scores, c_count, intent, rationale,
                raw_similarity=raw, constraints=constraints, agreement=c_factor,
            ))
        return scored


# --- Keyword fallback ---------------------------------------------------------

def _score_with_keywords(
    user_preference: str,
    results: list[ProviderResult],
    intent: QueryIntent,
    constraints: QueryConstraints,
    agreement: list[tuple[int, float]],
) -> list[RankedResult]:
    pref_tokens = _tokens(user_preference)
    scored: list[RankedResult] = []
    for i, r in enumerate(results):
        overlap, raw = _keyword_overlap(pref_tokens, r)
        similarity = _calibrate_similarity(raw, "keyword")
        axis_scores = _compute_gap_scores(r, constraints)
        c_count, c_factor = agreement[i]
        rationale = (
            f"[keyword fallback] {overlap} terms matched"
            + (f", {intent.value} axis" if intent != QueryIntent.GENERAL else "")
            + (f", {c_count} providers agreed" if c_count > 1 else "")
            + (" — sponsored penalty applied" if r.sponsored else "")
        )
        scored.append(_assemble_score(
            r, similarity, axis_scores, c_count, intent, rationale,
            raw_similarity=raw, constraints=constraints, agreement=c_factor,
        ))
    return scored


def _keyword_overlap(pref_tokens: set[str], r: ProviderResult) -> tuple[int, float]:
    """(matched terms, share of the preference's terms found in the result)."""
    overlap = len(pref_tokens & _tokens(f"{r.title} {r.snippet}"))
    return overlap, overlap / max(len(pref_tokens), 1)


# --- Similarity calibration ---------------------------------------------------

def _calibrate_similarity(raw: float, backend: str) -> float:
    """Map a backend's raw similarity onto 0-1 with its SIMILARITY_BOUNDS.

    Fixed bounds rather than rescaling each query's candidates (min-max):
      - A query has 5-40 candidates, so its own min and max are noisy. Two
        near-ties would be stretched to 0 and 1, turning a meaningless
        difference into the full 50%.
      - Min-max makes one result's score depend on which other results came
        back. An unrelated outlier would squash everyone else's similarity
        into a smaller range and could reorder them.
    Fixed bounds calibrate the instrument instead: the same raw value always
    gets the same score, and a weak candidate set scores weakly.
    """
    low, high = SIMILARITY_BOUNDS[backend]
    return _clamp01((raw - low) / (high - low))


# --- Shared score assembly ----------------------------------------------------

def _assemble_score(
    r: ProviderResult,
    similarity: float,
    axis_scores: dict[str, float],
    consensus_count: int,
    intent: QueryIntent,
    rationale: str,
    raw_similarity: float | None = None,
    constraints: QueryConstraints | None = None,
    agreement: float | None = None,
) -> RankedResult:
    """Combine the scoring components into a RankedResult.

    The embedding and keyword paths differ only in how they compute
    `similarity` (cosine vs. token overlap) and `rationale`. Everything after
    that — axis weighting, agreement, limits, sponsored penalty, and the
    final formula — is identical, and lived as two byte-for-byte copies that
    repeatedly drifted when one was edited and the other missed. This is the
    single owner of that arithmetic; both paths pass their already-computed
    similarity and rationale in.

    `similarity` is the calibrated 0-1 value (_calibrate_similarity) and
    `raw_similarity` what the backend measured before calibration. The raw
    value only travels in the breakdown, so the bounds can be audited and
    re-measured; it defaults to `similarity` for callers with no raw value.

    `constraints` are the user's limits; without them nothing is over a limit.

    `agreement` is the 0-1 factor from _agreement. Omitted, the
    `consensus_count` providers are taken as independent and unranked.

    Final formula (see the module docstring): every term is weight x (0-1
    value) and the three weights sum to 1.0. The limits then scale the whole
    of that, not just the axis term: on its own the axis term carries 35%, so
    a result far over budget could still outrank one within it on a better
    text match. The sponsored penalty is subtracted last so an ad is demoted
    regardless of how well it matches.
    """
    scored = _axis_scored_mask(r)
    axis_bonus = _axis_bonus(axis_scores, intent, scored)
    c_factor = (
        _clamp01((consensus_count - 1) / AGREEMENT_CAP) if agreement is None else agreement
    )
    penalty = SPONSORED_PENALTY if r.sponsored else 0.0
    satisfaction, violations = _limit_satisfaction(r, constraints or QueryConstraints())
    multiplier = LIMITS_FLOOR + (1.0 - LIMITS_FLOOR) * satisfaction

    base = (
        W_SIMILARITY * similarity
        + W_AXIS * axis_bonus
        + W_CONSENSUS * c_factor
    )
    final_score = base * multiplier - penalty

    return RankedResult(
        result=r,
        score=round(final_score, 4),
        rationale=rationale,
        axis_scores=axis_scores,
        consensus_count=consensus_count,
        axis_scored=scored,
        # Each term's 0-1 value and weighted contribution, so a consumer can
        # show the arithmetic rather than restating the total. similarity_raw
        # is the backend's value before calibration and is not part of the sum;
        # limits_reduction is what the limits took off, so
        #   score = the three *_weighted - limits_reduction - sponsored_penalty.
        score_breakdown={
            "similarity": round(similarity, 4),
            "similarity_raw": round(
                similarity if raw_similarity is None else raw_similarity, 4
            ),
            "similarity_weighted": round(W_SIMILARITY * similarity, 4),
            "axis": round(axis_bonus, 4),
            "axis_weighted": round(W_AXIS * axis_bonus, 4),
            "consensus": round(c_factor, 4),
            "consensus_weighted": round(W_CONSENSUS * c_factor, 4),
            "limits_multiplier": round(multiplier, 4),
            "limits_reduction": round(base * (1.0 - multiplier), 4),
            "sponsored_penalty": round(penalty, 4),
        },
        violations=violations,
    )


# --- Limits -------------------------------------------------------------------

def _limit_satisfaction(r: ProviderResult, c: QueryConstraints) -> tuple[float, list[str]]:
    """How far `r` satisfies the user's limits (0-1), and how it breaks them.

    Each limit is a satisfaction function rather than a pass/fail filter. For
    a budget B:

        u(price) = 1                                    if price <= B
                 = max(0, 1 - (price - B) / (0.25 B))   otherwise

    and the minimum rating falls the same way over 0.5★. Both reach zero
    exactly where the hard filter used to cut results off. They combine by
    product, so breaking both limits costs more than breaking one. A limit the
    result gave no data for is not a violation: missing data is not evidence
    (docs/DESIGN.md §4).

    Distance is not a limit here. The old filter never enforced it, and
    "nearby" sets a 1-mile max_distance the user never typed, so treating it
    as a limit would demote results against a number nobody gave. It is still
    scored on the P2 axis.
    """
    satisfaction = 1.0
    violations: list[str] = []
    if c.budget is not None and r.price is not None and r.price > c.budget:
        over = r.price - c.budget
        # max(..., 1.0) guards a $0 budget, as in _compute_gap_scores.
        satisfaction *= max(0.0, 1.0 - over / (BUDGET_TOLERANCE * max(c.budget, 1.0)))
        violations.append(f"${over:.2f} over budget")
    if c.min_rating is not None and r.rating is not None and r.rating < c.min_rating:
        under = c.min_rating - r.rating
        satisfaction *= max(0.0, 1.0 - under / RATING_TOLERANCE)
        violations.append(f"{under:.2g}★ under minimum")
    return satisfaction, violations


def no_exact_match(results: list[ProviderResult], c: QueryConstraints) -> bool:
    """True when every result breaks at least one of the user's limits.

    Nothing is filtered out, so the ranking is then of the closest matches,
    and the reply has to say so rather than present them as matches.
    """
    return bool(results) and all(_limit_satisfaction(r, c)[1] for r in results)


# --- Real-gap axis scoring ----------------------------------------------------

def _compute_gap_scores(r: ProviderResult, c: QueryConstraints) -> dict[str, float]:
    """Compute normalised 0-1 scores for each P axis using real constraint gaps.

    Gap convention: negative gap = candidate meets or beats the constraint.
    We map gap → score so that meeting the constraint gives 1.0 and badly
    missing it gives 0.0.

    When no constraint is set for an axis but the candidate has data, we score
    the raw value on an absolute scale. When the candidate has NO data for an
    axis, the score is a neutral 0.5 placeholder — but _axis_scored_mask()
    reports that axis as unscored so _axis_bonus() can drop it from the
    weighted average instead of averaging the placeholder in. See the note in
    _axis_bonus about why "missing" must not mean "mediocre".
    """

    # P1 — Price: lower is better
    if c.budget is not None and r.price is not None:
        gap = r.price - c.budget          # negative = under budget
        # Map: gap=-budget (free) → 1.0, gap=0 → 0.75, gap=budget → 0.0
        p1 = max(0.0, min(1.0, 0.75 - (gap / max(c.budget, 1.0)) * 0.75))
    elif r.price is not None:
        # No budget set — score by absolute price (lower = better, $100 ceiling)
        p1 = max(0.0, 1.0 - (r.price / 100.0))
    else:
        p1 = 0.5

    # P2 — Distance: closer is better
    if c.max_distance is not None and r.distance is not None:
        gap = r.distance - c.max_distance  # negative = within range
        p2 = max(0.0, min(1.0, 0.75 - (gap / max(c.max_distance, 0.1)) * 0.75))
    elif r.distance is not None:
        # No distance constraint — score by absolute distance (5 mile ceiling)
        p2 = max(0.0, 1.0 - (r.distance / 5.0))
    else:
        p2 = 0.5

    # P3 — Rating: higher is better
    if c.min_rating is not None and r.rating is not None:
        gap = c.min_rating - r.rating      # negative = meets or exceeds threshold
        if gap <= 0:
            headroom = max(5.0 - c.min_rating, 0.1)
            p3 = 0.6 + 0.4 * min(-gap / headroom, 1.0)
        else:
            p3 = max(0.0, 0.6 - gap * 1.2)
    elif r.rating is not None:
        p3 = r.rating / 5.0
    else:
        p3 = 0.5

    # ProviderResult already drops out-of-range values, but a field assigned
    # after construction (enrichment sets distance) skips that check. Clamping
    # here keeps the 0-1 contract the final score's weights depend on.
    return {
        "P1_price":    round(_clamp01(p1), 3),
        "P2_distance": round(_clamp01(p2), 3),
        "P3_rating":   round(_clamp01(p3), 3),
    }


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _axis_scored_mask(r: ProviderResult) -> dict[str, bool]:
    """Report which axes the candidate actually has data for.

    An axis is scoreable only when the provider supplied a value. This is not
    a detail: AI providers (OpenAI, Gemini, Ollama, WatsonX) never return
    distance — they have no location context and prompt.py deliberately forbids
    them from inventing one — and search providers like Brave return no
    structured fields at all.
    """
    return {
        "P1_price":    r.price is not None,
        "P2_distance": r.distance is not None,
        "P3_rating":   r.rating is not None,
    }


# Intent → per-axis weight. Weights are renormalised over whichever axes have
# data, so these are ratios rather than absolute shares.
_INTENT_AXIS_WEIGHTS: dict[QueryIntent, dict[str, float]] = {
    QueryIntent.PRICE:    {"P1_price": 0.60, "P2_distance": 0.20, "P3_rating": 0.20},
    QueryIntent.DISTANCE: {"P1_price": 0.20, "P2_distance": 0.60, "P3_rating": 0.20},
    QueryIntent.RATING:   {"P1_price": 0.20, "P2_distance": 0.20, "P3_rating": 0.60},
    QueryIntent.GENERAL:  {"P1_price": 1 / 3, "P2_distance": 1 / 3, "P3_rating": 1 / 3},
}

# The axis each intent is "about". GENERAL has no dominant axis, so it is
# absent here and renormalises freely across whatever data exists.
_INTENT_AXIS: dict[QueryIntent, str] = {
    QueryIntent.PRICE:    "P1_price",
    QueryIntent.DISTANCE: "P2_distance",
    QueryIntent.RATING:   "P3_rating",
}


def _axis_bonus(
    axis_scores: dict[str, float],
    intent: QueryIntent,
    scored: dict[str, bool] | None = None,
) -> float:
    """Weighted axis score over the axes that actually have data.

    Intent shifts the weights so the dominant axis gets more influence, but
    the other axes still count. This handles "cheap AND nearby" queries
    correctly instead of winner-take-all on a single axis.

    Base weights per intent (dominant / secondary / tertiary):
      PRICE:    60% / 20% / 20%
      DISTANCE: 60% / 20% / 20%
      RATING:   60% / 20% / 20%
      GENERAL:  33% / 33% / 33%

    `scored` marks which axes have real data. Weights are renormalised over
    only those axes, so a result with price and rating but no distance is
    judged on price and rating alone rather than being pulled toward the
    neutral 0.5 placeholder.

    Why this matters: treating "no data" as a mediocre 0.5 lets a bare search
    link with no structured fields score 0.50 on every axis, landing within
    ~0.11 of a result that perfectly satisfies every constraint — less than
    the 0.20 sponsored penalty. Missing data must not be scoreable as
    mediocrity, or the axis system rewards providers for telling us nothing.

    Renormalisation alone would over-reward silence on the axis the user
    actually asked about: on a DISTANCE query, a result with no distance would
    have its 60% redistributed onto price and rating, letting it beat a result
    that really is 0.05 mi away. So when the intent axis itself is unscored we
    substitute a neutral 0.5 for it and keep its weight in the denominator.
    The result is judged on what it disclosed, but it cannot win the axis it
    stayed silent on.

    When no axis has data, there is nothing to rank on and we return the
    neutral 0.5. `scored=None` scores all three axes, preserving the old
    behaviour for callers that have no ProviderResult to inspect.
    """
    weights = _INTENT_AXIS_WEIGHTS[intent]

    if scored is None:
        scored = {axis: True for axis in weights}

    if not any(scored.get(axis) for axis in weights):
        return 0.5

    intent_axis = _INTENT_AXIS.get(intent)

    total_weight = 0.0
    weighted_sum = 0.0
    for axis, w in weights.items():
        if scored.get(axis):
            weighted_sum += w * axis_scores[axis]
            total_weight += w
        elif axis == intent_axis:
            # Unscored intent axis: neutral value, weight retained so the
            # silence is not converted into credit on the other axes.
            weighted_sum += w * 0.5
            total_weight += w

    if not total_weight:
        return 0.5

    disclosed = weighted_sum / total_weight

    # Renormalising alone judged a partial result on its best axis *alone*,
    # while a complete result was judged on the average of all three. A venue
    # disclosing only a strong price scored 0.90; one disclosing a good price,
    # distance and rating scored 0.85 — so telling us more could only ever hurt.
    # Observed live: four results with "no data" on two axes outranked a result
    # that reported everything.
    #
    # The intent-axis guard above only ever protected one axis, and on a GENERAL
    # query there is no intent axis at all, so nothing was guarded.
    #
    # So pull an incomplete result toward neutral in proportion to what it
    # withheld. It is still judged on what it disclosed — a genuinely cheap
    # place still scores well on price — but it cannot outrank a result that
    # disclosed the same value on every axis. Full disclosure is a no-op
    # (coverage 1.0), so complete results are scored exactly as before.
    coverage = total_weight / sum(weights.values())
    return disclosed * coverage + 0.5 * (1.0 - coverage)


# --- Entity resolution --------------------------------------------------------
# Agreement and duplicate collapsing both need to know when two results are the
# same real-world place. Embedding similarity of title + snippet merged
# different places on the same topic, and exact titles split "Joe's Pizza" from
# "Joe's Pizza (Broadway)" while merging namesakes miles apart. Results are now
# matched on their names, qualifiers stripped, and told apart by distance.

# Where a name ends and a qualifier starts: "Joe's Pizza (Broadway)",
# "Joe's Pizza - Greenwich Village - Yelp", "JOE'S PIZZA, New York City".
_QUALIFIER = re.compile(r"\s*(?:[(\[]|\s[-–—|·@]\s|:\s|,\s)")


def _resolve_entities(results: list[ProviderResult]) -> list[int]:
    """Which real-world place each result is: one entity id per result.

    Two results are the same place when their titles are the same or their
    names match (_names_match), and nothing says otherwise
    (_can_be_same_place). Groups merge only when that holds for every pair
    across them, so a vague "Shake Shack" can't chain "Shake Shack Madison"
    and "Shake Shack Brooklyn" into one place, nor two branches miles apart.
    """
    names = [_name_tokens(r.title) for r in results]
    keys = [_normalise(r.title) for r in results]

    def same_place(x: int, y: int) -> bool:
        named_alike = (bool(keys[x]) and keys[x] == keys[y]) or _names_match(names[x], names[y])
        return named_alike and _can_be_same_place(results[x], results[y])

    entity = list(range(len(results)))
    members = {i: [i] for i in range(len(results))}
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            a, b = entity[i], entity[j]
            if a == b or not same_place(i, j):
                continue
            if all(same_place(x, y) for x in members[a] for y in members[b]):
                for x in members[b]:
                    entity[x] = a
                members[a] += members.pop(b)
    return entity


def _name_tokens(title: str) -> list[str] | None:
    """The words that identify a result's place, normalised; None if not a place.

    Drops the qualifier, apostrophes, a leading "the" and a plural or
    possessive "s", so "The Joe's Pizza (Broadway)" and "Joes Pizza" both read
    "joe pizza". A title that doesn't look like a venue ("The 10 Best Tacos in
    Brooklyn") gets None: a listicle is not a place, so it can't agree with one.
    """
    name = _QUALIFIER.split(title.strip(), maxsplit=1)[0]
    if not looks_like_a_venue(name):
        return None
    name = name.lower().replace("'", "").replace("’", "").replace("&", " and ")
    words = "".join(c if c.isalnum() else " " for c in name).split()
    if words[:1] == ["the"]:
        words = words[1:]
    stemmed = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
               for w in words]
    return stemmed or None


def _names_match(a: list[str] | None, b: list[str] | None) -> bool:
    """Do two normalised names name the same place?

    They must share a distinctive word, so generic ones ("pizza", "cafe") can't
    make "Joe's Pizza" and "Prince Street Pizza" one place, and must not carry
    different numbers ("Los Tacos No. 1" and "No. 2" are two places). Then
    either one is the other with words added ("Shake Shack" / "Shake Shack
    Madison Square Park"), or the two are close as strings by Jaro-Winkler,
    which forgives "Katz's Deli" for "Katz's Delicatessen" but not "Joe's
    Pizza" for "Joe's Shanghai".
    """
    if not a or not b:
        return False
    if a == b:
        return True
    if not (_distinctive_words(a) & _distinctive_words(b)):
        return False
    numbers_a = {w for w in a if w.isdigit()}
    numbers_b = {w for w in b if w.isdigit()}
    if numbers_a and numbers_b and numbers_a != numbers_b:
        return False
    shorter, longer = sorted((a, b), key=len)
    if longer[: len(shorter)] == shorter:
        return True
    return _jaro_winkler(" ".join(a), " ".join(b)) >= NAME_MATCH_THRESHOLD


def _distinctive_words(words: list[str]) -> set[str]:
    return {w for w in words if len(w) > 1 and w not in _GENERIC_WORDS}


def _can_be_same_place(a: ProviderResult, b: ProviderResult) -> bool:
    """False when something says two results are different places, whatever their names."""
    # Measured from the same user, one place is one distance. This is what
    # tells namesakes and branches of a chain apart.
    if a.distance is not None and b.distance is not None:
        if abs(a.distance - b.distance) > SAME_PLACE_MILES:
            return False
    # A provider that lists two different names means two places.
    if a.provider == b.provider and _normalise(a.title) != _normalise(b.title):
        return False
    return True


def _jaro_winkler(a: str, b: str) -> float:
    """Jaro-Winkler similarity, 0-1: forgiving of typos and endings, strict about starts."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    window = max(max(len(a), len(b)) // 2 - 1, 0)
    a_hit = [False] * len(a)
    b_hit = [False] * len(b)
    matches = 0
    for i, ch in enumerate(a):
        for j in range(max(0, i - window), min(len(b), i + window + 1)):
            if not b_hit[j] and b[j] == ch:
                a_hit[i] = b_hit[j] = True
                matches += 1
                break
    if not matches:
        return 0.0
    a_seq = [c for c, hit in zip(a, a_hit) if hit]
    b_seq = [c for c, hit in zip(b, b_hit) if hit]
    transpositions = sum(x != y for x, y in zip(a_seq, b_seq)) / 2
    jaro = (matches / len(a) + matches / len(b) + (matches - transpositions) / matches) / 3
    prefix = 0
    for x, y in zip(a[:4], b[:4]):
        if x != y:
            break
        prefix += 1
    return jaro + prefix * 0.1 * (1.0 - jaro)


# --- Agreement ------------------------------------------------------------------

def _agreement(
    results: list[ProviderResult], entities: list[int],
) -> list[tuple[int, float]]:
    """(providers naming the place, 0-1 agreement factor) for each result."""
    votes: dict[int, dict[str, int | None]] = {}
    for r, e in zip(results, entities):
        ranks = votes.setdefault(e, {})
        # A provider naming the place twice votes once, at its better rank.
        if r.provider not in ranks or _rank_weight(r.rank) > _rank_weight(ranks[r.provider]):
            ranks[r.provider] = r.rank
    factors = {e: _agreement_factor(ranks) for e, ranks in votes.items()}
    return [(len(votes[e]), factors[e]) for e in entities]


def _agreement_factor(ranks: dict[str, int | None]) -> float:
    """How much independent support beyond its first vote a place has, 0-1.

    Each vote is weighted by reciprocal rank fusion — RRF(d) = sum over
    providers of 1 / (k + rank) — scaled so a provider's top answer counts 1.
    RRF uses only each provider's own order, so it needs no calibration across
    their scores. Votes are then counted in independent witnesses: the best
    vote of each kind in full, further votes of that kind at
    REPEAT_VOTE_WEIGHTS. The first witness is the place's nomination, not
    agreement, so it is subtracted; AGREEMENT_CAP more earn the full term.
    """
    by_kind: dict[str, list[float]] = {}
    for provider, rank in ranks.items():
        kind = PROVIDER_KINDS.get(provider, provider)
        by_kind.setdefault(kind, []).append(_rank_weight(rank))
    witnesses = 0.0
    for kind, weights in by_kind.items():
        weights.sort(reverse=True)
        witnesses += weights[0] + REPEAT_VOTE_WEIGHTS.get(kind, 1.0) * sum(weights[1:])
    return _clamp01((witnesses - 1.0) / AGREEMENT_CAP)


def _rank_weight(rank: int | None) -> float:
    """A vote's RRF weight, (k + 1) / (k + rank): 1 for a provider's top answer.

    A provider that gives no order votes as if for its top answer.
    """
    return 1.0 if rank is None else (RRF_K + 1) / (RRF_K + max(rank, 1))


def _collapse_duplicates(
    scored: list[RankedResult], entities: list[int],
) -> list[RankedResult]:
    """Best first, one entry per real-world place.

    Without this a place every provider named took a slot per mention.
    Observed live — "Shake Shack" held three of five, and the agreement bonus
    made it worse, since the copies score alike and land together at the top.

    Runs after scoring, so the copy kept is the best-scoring one and keeps the
    agreement it earned. `scored` and `entities` are in the order of the results.
    """
    order = sorted(range(len(scored)), key=lambda i: scored[i].score, reverse=True)
    seen: set[int] = set()
    unique: list[RankedResult] = []
    for i in order:
        if entities[i] in seen or not _normalise(scored[i].result.title):
            continue
        seen.add(entities[i])
        unique.append(scored[i])
    dropped = len(scored) - len(unique)
    if dropped:
        logger.info("Collapsed %d duplicate result(s) before top-k", dropped)
    return unique


# --- Maths & helpers ----------------------------------------------------------

def _tokens(text: str) -> set[str]:
    return {t.lower().strip(".,!?;:") for t in text.split() if len(t) > 2}


def _normalise(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum() or c.isspace()).strip()


def _cosine(a: list[float], b: list[float]) -> float:
    dot   = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(y * y for y in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def _explain(
    similarity: float,
    axis_scores: dict[str, float],
    intent: QueryIntent,
    consensus_count: int,
    constraints: QueryConstraints,
    sponsored: bool | None,
) -> str:
    tag  = "strong match" if similarity > 0.7 else "partial match" if similarity > 0.4 else "weak match"
    base = f"{tag} (similarity {similarity:.2f})"

    if intent == QueryIntent.PRICE and constraints.budget is not None:
        base += f", P1 price score {axis_scores['P1_price']:.2f} (budget ${constraints.budget})"
    elif intent == QueryIntent.DISTANCE and constraints.max_distance is not None:
        base += f", P2 distance score {axis_scores['P2_distance']:.2f} (within {constraints.max_distance} mi)"
    elif intent == QueryIntent.RATING and constraints.min_rating is not None:
        base += f", P3 rating score {axis_scores['P3_rating']:.2f} (min {constraints.min_rating}★)"
    elif intent != QueryIntent.GENERAL:
        axis_key = {"price": "P1_price", "distance": "P2_distance", "rating": "P3_rating"}[intent.value]
        base += f", {intent.value} axis {axis_scores[axis_key]:.2f}"

    if consensus_count > 1:
        base += f", {consensus_count} providers agreed"
    if sponsored:
        base += f" — sponsored, penalty {SPONSORED_PENALTY} applied"

    return base
