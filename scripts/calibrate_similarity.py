"""Measure the similarity bounds the ranker calibrates with (SIMILARITY_BOUNDS).

    poetry run python scripts/calibrate_similarity.py                      # built-in queries
    poetry run python scripts/calibrate_similarity.py --queries q.txt      # one query per line
    poetry run python scripts/calibrate_similarity.py --near 40.758,-73.9855

The ranker maps each similarity backend's raw value from (low, high) onto 0-1
before weighting it (docs/DESIGN.md §2). The bounds should be the 5th and 95th
percentiles of raw similarity over real searches. This runs the queries through
the providers configured in .env, scores every result against its query with
each backend reachable from here (Ollama, OpenAI, keyword overlap), and prints
those percentiles next to the current bounds.

Every query is a real fan-out and spends provider credit like a search does.
Use queries like the ones your users send. A few hundred results per backend
is a reasonable minimum before trusting the numbers. --near sends a location,
which Google Places needs and which tells the AI providers the neighbourhood,
as the UI does.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
from pathlib import Path

# Run as a file, Python puts scripts/ on the path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# The UI's demo queries, plus a few more of the same kind.
DEFAULT_QUERIES = [
    "Find the top 3 lunch spots under $15, rated at least 4 stars",
    "Best rated coffee shops near me",
    "Cheapest pizza delivery under $10",
    "Top rated sushi restaurants within 2 miles",
    "cheap lunch nearby",
    "vegetarian dinner under $25",
    "late night tacos",
    "quiet cafe with wifi to work from",
    "family friendly brunch rated 4.5 stars",
    "best ramen within 1 mile",
]

# Below this many results per backend, the 5th/95th percentiles are too noisy
# to replace the current bounds with.
MIN_SAMPLES = 200


def percentile_bounds(values: list[float]) -> tuple[float, float]:
    """The 5th and 95th percentiles of `values`."""
    cuts = statistics.quantiles(values, n=20, method="inclusive")
    return cuts[0], cuts[-1]


def report(samples: dict[str, list[float]], n_queries: int) -> str:
    """The percentile table and suggested SIMILARITY_BOUNDS entries."""
    from angel_filter.ranker import SIMILARITY_BOUNDS

    lines = [
        f"Raw similarity per backend, over {n_queries} queries:",
        "",
        f"{'backend':<9} {'results':>7} {'p5':>6} {'median':>7} {'p95':>6}   current bounds",
    ]
    suggested = []
    for backend, values in samples.items():
        low, high = SIMILARITY_BOUNDS[backend]
        current = f"({low:.2f}, {high:.2f})"
        if len(values) < 2:
            lines.append(f"{backend:<9} {len(values):>7} {'-':>6} {'-':>7} {'-':>6}   {current}")
            continue
        p5, p95 = percentile_bounds(values)
        lines.append(
            f"{backend:<9} {len(values):>7} {p5:>6.2f} {statistics.median(values):>7.2f} "
            f"{p95:>6.2f}   {current}"
        )
        if len(values) >= MIN_SAMPLES and p95 > p5:
            suggested.append(f'    "{backend}": ({p5:.2f}, {p95:.2f}),')

    lines.append("")
    if suggested:
        lines.append("Suggested SIMILARITY_BOUNDS entries (angel_filter/ranker.py):")
        lines.extend(suggested)
    thin = [b for b, v in samples.items() if len(v) < MIN_SAMPLES]
    if thin:
        lines.append(
            f"Too few results to suggest bounds for: {', '.join(thin)} "
            f"(need {MIN_SAMPLES}). Run more queries."
        )
    return "\n".join(lines)


async def collect(queries: list[str], lat: float | None, lng: float | None) -> dict[str, list[float]]:
    """Raw similarity of every result to its query, per backend."""
    from angel_filter.constraints import extract_constraints
    from angel_filter.geocode import describe_location
    from angel_filter.ranker import Ranker, _cosine, _keyword_overlap, _tokens
    from angel_filter.server import ORCHESTRATOR  # the providers configured in .env

    ranker = Ranker()
    samples: dict[str, list[float]] = {"keyword": []}
    if await ranker._has_ollama():
        samples["ollama"] = []
    if await ranker._has_openai():
        samples["openai"] = []
    print(f"Providers: {', '.join(p.name for p in ORCHESTRATOR.providers)}")
    print(f"Backends:  {', '.join(samples)}\n")

    for query in queries:
        constraints = extract_constraints(query)
        constraints.user_lat, constraints.user_lng = lat, lng
        if lat is not None and lng is not None:
            constraints.user_locality = await describe_location(lat, lng)
        batches = await asyncio.gather(
            *(ORCHESTRATOR._safe_query(p, query, constraints) for p in ORCHESTRATOR.providers)
        )
        results = [r for batch in batches if batch for r in batch]
        print(f"  {len(results):3d} results  {query}")
        if not results:
            continue

        pref_tokens = _tokens(query)
        samples["keyword"] += [_keyword_overlap(pref_tokens, r)[1] for r in results]
        for backend in samples.keys() - {"keyword"}:
            embed_all = ranker._embed_all_ollama if backend == "ollama" else ranker._embed_all_openai
            embeddings = await embed_all(results)
            query_vec = await ranker._embed_query(query, backend)
            samples[backend] += [_cosine(query_vec, embeddings[i]) for i in range(len(results))]
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--queries", type=Path, help="text file, one query per line")
    parser.add_argument("--near", help="user location as LAT,LNG")
    args = parser.parse_args()

    queries = DEFAULT_QUERIES
    if args.queries:
        queries = [q.strip() for q in args.queries.read_text().splitlines() if q.strip()]
    lat = lng = None
    if args.near:
        lat, lng = (float(v) for v in args.near.split(","))

    samples = asyncio.run(collect(queries, lat, lng))
    print()
    print(report(samples, len(queries)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
