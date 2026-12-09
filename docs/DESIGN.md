# Design

How Angel Filter ranks results, and why it works the way it does. Several
choices here look odd until you know what they prevent. Each section ends with
a **Before you change this** note so you don't undo one by accident.

---

## 1. The score

Every result gets one number:

```
score = ( 0.50 × similarity        0–1, calibrated (§2)
        + 0.35 × axis_score        0–1
        + 0.15 × consensus_factor  0–1 )
        × limits                   0.10–1, 1 within the user's limits (§3)
        − 0.20 if sponsored
```

Both scoring paths (embeddings and the keyword fallback) compute this in one
function, `_assemble_score` in [ranker.py](../angel_filter/ranker.py). The
weights are constants at the top of that file (`W_SIMILARITY`, `W_AXIS`,
`W_CONSENSUS`, `LIMITS_FLOOR`, `SPONSORED_PENALTY`).

**Before you change this:** the three weights add up to 1.0, and each term is a
weight times a 0–1 value, so an unsponsored result always scores between 0 and
1. Keep it that way when tuning. Folding a weight into its own term as well
applies it twice and quietly shrinks that signal. `test_assemble_score.py`
pins the constants. A weight only means what it says if its term actually
spans 0–1 across real results; that's why similarity is calibrated (§2).

---

## 2. Similarity (50%)

The **preference** (if the user gave one, otherwise the query) and each
result's title and snippet are embedded. The cosine similarity between them is
the raw similarity, which is calibrated onto 0–1 before it's weighted (below).

Embedding backends, in order: Ollama `nomic-embed-text` (local), then OpenAI
`text-embedding-3-small` (for cloud deploys where Ollama can't run), then
keyword overlap (the share of the query's words found in the result) as a last
resort. Ollama embedding calls run concurrently on the async client, so
ranking N results costs about one round trip, not N.

### Calibration

A term's real influence on the ranking is its weight times how far it varies
across the candidates. Cosine similarities for one query sit in a narrow band
(with `nomic-embed-text`, roughly 0.55–0.75), so uncalibrated, the "50%"
similarity term separated the best and worst match by about 0.10, while the
35% axis term, spanning 0–1, could separate them by 0.35. The stated weights
described a ranking we didn't have.

So each backend's raw value is mapped linearly from fixed bounds onto 0–1, and
clamped. The bounds are `SIMILARITY_BOUNDS` in
[ranker.py](../angel_filter/ranker.py):

| Backend | Raw similarity | Bounds (low, high) |
|---|---|---|
| `ollama` | `nomic-embed-text` cosine | 0.40, 0.80 |
| `openai` | `text-embedding-3-small` cosine | 0.15, 0.60 |
| `keyword` | share of query words matched | 0.00, 0.60 |

**These bounds are provisional.** They're estimates from each model's typical
range, not measurements from this project's searches. They should be the 5th
and 95th percentiles of raw similarity over real searches. To measure them,
run:

```bash
poetry run python scripts/calibrate_similarity.py --near 40.758,-73.9855
```

It runs sample queries (or yours, with `--queries file.txt`) through your
configured providers, scores every result with each backend it can reach, and
prints the percentiles with ready-to-paste bounds. Every query is a real,
paid fan-out.

**Why fixed bounds, not each query's own minimum and maximum?** Min-max
scaling per query has two problems:

- **It amplifies noise.** A query has 5–40 candidates, so two near-ties get
  stretched to 0 and 1, and a meaningless difference becomes the full 50%.
- **It makes a result's score depend on the other results.** One unrelated
  outlier stretches the range, squashes everyone else's similarity, and can
  reorder them.

Fixed bounds calibrate the instrument instead. The same raw value always gets
the same score, and a set of weak matches still scores as weak.

**Why only similarity?** The axis scores are already on an absolute 0–1 scale
anchored to the user's limits (meeting a budget scores 0.75; §3), and §4's
missing-data rules depend on 0.5 meaning "neutral". Rescaling them per query
would turn a $9-versus-$10 difference into the axis term's full weight. The
consensus factor only takes 0, 0.5 and 1, so it's already on the same scale.
Neither was changed.

Expect rankings to lean more on how well the text matches: that's the stated
50% taking effect. Each result's `score_breakdown` carries `similarity` (the
calibrated value that's weighted) and `similarity_raw` (what the backend
measured), and the UI shows both.

**An embedding failure never fails the search.** By the time the ranker runs,
the providers have already been paid for. If the embedding call fails, that
search is scored by keyword overlap, and the backend is probed again on the
next search. A probe that finds no backend is retried after 60 seconds, so a
backend started after the server is picked up without a restart. The Ollama
client times out after 30 seconds.

**Before you change this:** if you change an embedding model, update
`DEFAULT_EMBED_MODEL` or `OPENAI_EMBED_MODEL` in `ranker.py`, re-measure that
backend's `SIMILARITY_BOUNDS`, and update the docs. Bounds measured for one
model mean nothing for another. `test_similarity_calibration.py` pins the
behaviour, not the numbers, so new bounds don't break it. Keep every call
async. A blocking call here stalls the whole server.

---

## 3. The three axes (35%)

### Constraints and gap scores

[constraints.py](../angel_filter/constraints.py) pulls explicit limits out of
the query with regular expressions:

| Axis | Example | Gap |
|---|---|---|
| P1 price | `under $15` | `price − budget` (negative means under budget) |
| P2 distance | `within 1 mile` | `distance − max_distance` (negative means closer) |
| P3 rating | `rated 4 stars` | `min_rating − rating` (negative means it meets the bar) |

Each gap maps to a 0–1 score (`_compute_gap_scores`). Meeting a limit scores
well, and beating it scores better, so the axis still separates results that
all qualify. With a minimum of 4 stars, a 4.0★ result scores 0.60 on P3 and a
5.0★ result scores 1.00.

### Limits: satisfied by degrees, not filtered

The budget and minimum rating used to be a hard filter. A result more than
25% over budget or more than 0.5★ under the minimum was dropped, and one short
of that wasn't touched. So on a "$15" query, $15.50 was treated like $18, and
$19 like $40. If everything failed, the filter kept everything and nobody was
told.

Now each limit is a **satisfaction function** (`_limit_satisfaction`), as in
fuzzy decision-making. For a budget B:

```
u(price) = 1                                    if price ≤ B
         = max(0, 1 − (price − B) / (0.25 B))   otherwise
```

The minimum rating works the same way over 0.5★. Each reaches zero exactly
where the old filter cut off, and the two combine by product, so breaking both
costs more than breaking one. A result with no data for a limit doesn't break
it (§4).

The satisfaction scales the result's score:
`limits = 0.10 + 0.90 × satisfaction`. Three choices are deliberate:

- **It scales the whole score, not just the axis term.** The axis term carries
  35%, so scaling only that would let a result far over budget outrank one
  within it on a better text match alone: a perfect match at $40 would keep
  0.50 from similarity. Scaled whole, it sinks below almost every qualifying
  result, as the filter it replaces guaranteed.
- **The floor is 0.10, not 0.** Results past the tolerance keep their order
  among themselves, so when nothing qualifies, the list is still the closest
  matches first rather than an arbitrary tie at zero.
- **Distance isn't a limit.** The old filter never enforced it, and "nearby"
  sets a 1-mile `max_distance` the user never typed, so it would demote
  results against a number nobody gave. Distance is still scored on P2.

Every result carries its `violations` ("$2.50 over budget",
"0.3★ under minimum") and `constraints_met`, and the UI tags each card. When
every result breaks a limit, the response sets `no_exact_match`, the NLIP
text reply opens with "Nothing met all your limits (…); closest matches
shown.", and the UI shows the same banner. `score_breakdown` shows the
multiplier and what it took off (`limits_multiplier`, `limits_reduction`).

The P3 scale is anchored to the same 0.5★ tolerance: a result 0.5★ under the
minimum scores 0.0 on P3 and has zero satisfaction. The two agree by
construction.

**Before you change this:** `test_soft_constraints.py` pins the formula, the
whole-score scaling and the floor. If you change `RATING_TOLERANCE`, change
the P3 gap score in `_compute_gap_scores` so the two still agree.

### Intent and priority

`detect_intent` looks for keywords ("cheap", "nearest", "best rated", …) to
decide which axis matters most. That axis gets 60% of the axis score and the
other two get 20% each. A general query splits evenly. No axis is ever
dropped to zero.

The user can override the guess. The UI's priority picker (Auto, Price,
Distance, Rating) sends a `priority` submessage over NLIP, or a `priority`
field on REST `/query`. Auto sends nothing. An unrecognised value logs a
warning and falls back to detection. Priority is part of the cache key,
because a price ranking and a rating ranking of the same query are different
results.

---

## 4. Missing data is not average data

This is the subtlest part of the ranker, and it's all in `_axis_bonus`.

Providers report different fields. The AI providers give price and rating but
never distance: they don't know where the user is, and would make it up. Brave
is a web search API, so its results are pages, not places, and have no price,
distance, or rating at all.

**Why not score a missing axis as 0.5?** Because then a bare search result
with no data at all lands within 0.11 of a result that meets every limit. That
gap is smaller than the 0.20 sponsored penalty, which would make the penalty
meaningless.

What happens instead:

1. **Weights are renormalised over the axes that have data.** A result with
   price and rating but no distance is judged on price and rating.
2. **The axis the user asked about can't be dodged.** If it's missing, it
   keeps its weight at a neutral 0.5 instead of being shared out. Otherwise a
   result that never said where it is could win a "nearest" query by being
   cheap.
3. **Leaving data out is never an advantage.** Renormalising alone would judge
   a partial result on its one best axis, while a complete result is judged on
   its average. A venue that reported only a strong price (0.90) would beat
   one reporting a good price, distance *and* rating (0.85 average). So an
   incomplete result is pulled toward neutral in proportion to how much it
   left out. It still gets credit for what it reported, but it can't outrank
   a result reporting the same values on every axis.
4. **Breaking a limit is worse than saying nothing.** Staying silent is
   penalised, but reporting a value that actually breaks a limit is penalised
   more. A venue 3 miles away on a "within 1 mile" query ranks below one that
   gave no distance at all.

**The API says which axes were real.** `axis_scores` holds a 0.5 placeholder
for a missing axis, which looks identical to a genuine 0.5. So every result
also carries `axis_scored`:

```json
"axis_scores": {"P1_price": 0.93, "P2_distance": 0.5, "P3_rating": 0.84},
"axis_scored": {"P1_price": true, "P2_distance": false, "P3_rating": true}
```

The UI uses it to show "no data" and to draw incomplete results hollow in the
3D plot.

**Before you change this:** `test_axis_scoring.py` and
`test_axis_scored_mask.py` encode every rule above. If a change makes one of
them fail, that's the design objecting, not a flaky test.

---

## 5. Distance: measured, never guessed

Distance (P2) comes from exactly two places, both in
[geocode.py](../angel_filter/geocode.py) and
[providers/google_places.py](../angel_filter/providers/google_places.py):

1. **The Google Places provider** returns nearby venues with coordinates and
   computes their distance directly.
2. **Enrichment.** After the fan-out, venues that other providers named but
   gave no distance for are geocoded through Places and measured against the
   user (haversine distance). A match whose name doesn't agree with what was
   asked for is rejected. Titles that look like articles ("The 10 Best Tacos
   in Brooklyn") are skipped, because they would geocode to *something*, and
   that something would be wrong. Anything that can't be resolved stays
   `None`.

**The AI providers are told the neighbourhood, not the position.** The user's
coordinates are turned into a place name ("Manhattan, NY") and added to every
AI prompt. Without this, the models were asked for "lunch nearby" with no idea
where nearby was, and invented places (*The Green Bowl*, *Taco Haven*) that
geocoded to nothing. With it, they return real ones (*Joe's Pizza*, *Los Tacos
No. 1*). The prompt still forbids `distance_miles`, because the model knows the
area, not the user's exact location.

### Enrichment cost

Every geocode is a billed Places call. A fan-out returns around 40 results and
the user sees 5, so unbounded it cost 17 lookups per query. Three layers limit
it:

| Layer | Default | What it does |
|---|---|---|
| Shortlist | 12 | Pre-ranks on the signals that cost nothing (keyword overlap, reported price and rating) and geocodes only the top 12. Results that already have a distance always stay. |
| Venue cache | — | Venue name → coordinates, kept for the life of the process. Names that couldn't be resolved are cached too, so an invented venue isn't looked up again. |
| Ceiling | 15 | Hard cap per query. |

Measured on a repeated query (clearing the query cache each time so the whole
pipeline runs): 17 → 6 → 4 → 2 lookups.

**Before you change this:** the shortlist is deliberately much larger than
`top_k`. On a distance query, distance carries 60% of the axis score, so it
has to be able to reorder the final ranking. A shortlist the size of `top_k`
would lock in the winner before distance was ever measured.

---

## 6. Agreement between providers (15%)

A place that several providers name gets a bonus. Two things decide how big
it is: whether the results really are the same place, and whether the
providers are independent witnesses.

### Which results are the same place

`_resolve_entities` groups the results into real-world places. Two results
are the same place when:

- **Their names match.** Names are compared after stripping qualifiers,
  apostrophes and a plural "s", so "Joe's Pizza (Broadway)", "Joe's Pizza -
  Greenwich Village - Yelp" and "Joes Pizza" all read "joe pizza". The two
  names must share a distinctive word, so the generic words `geocode.py`
  already ignores ("pizza", "cafe") can't make "Joe's Pizza" and "Prince
  Street Pizza" one place. They must not carry different numbers ("Los Tacos
  No. 1" and "No. 2"). Then one must be the other with words added ("Shake
  Shack Madison Square Park"), or the two must score ≥ 0.90 on Jaro-Winkler,
  which forgives "Katz's Deli" for "Katz's Delicatessen" but not "Joe's Pizza"
  for "Joe's Shanghai".
- **Nothing says they're different places.** Measured from the same user, one
  place is one distance, so two distances more than 0.1 mile apart are two
  places. That's what separates namesakes and branches of a chain. A provider
  that lists two different names means two places.

Groups merge only when this holds for **every pair** across them, so one
vague "Shake Shack" can't chain "Shake Shack Madison" and "Shake Shack
Brooklyn" together. Titles that look like articles ("The 10 Best Pizza
Places") never match a place.

This replaced two cruder rules. With embeddings, results clustered when their
title and snippet had cosine ≥ 0.75, which on `nomic-embed-text` put different
places on the same topic together. The keyword fallback needed identical
titles, which split "Joe's Pizza" from "Joe's Pizza (Broadway)". Both paths now
use the same resolver.

### Independent witnesses

The LLM providers (OpenAI, Gemini, Ollama, WatsonX) share much of their
training data and all get an identical prompt, so they name the same famous
places together whether or not those fit. By the Condorcet jury theorem,
votes like that add little: agreement is only evidence when the witnesses
are independent. Google Places and Brave look places up in separate real
indexes.

So votes are counted in independent witnesses (`_agreement_factor`). The first
vote of each kind (`PROVIDER_KINDS`: grounded or LLM) is one witness, and a
further vote of the same kind adds `REPEAT_VOTE_WEIGHTS`: a full witness for
another grounded source, a quarter for another LLM. A provider missing from
`PROVIDER_KINDS` counts as a kind of its own.

Each vote is also weighted by where that provider ranked the place, using
reciprocal rank fusion: `RRF(d) = Σ 1 / (k + rank)` with k = 60, scaled so a
provider's top answer counts 1. RRF uses only each provider's own order (the
`rank` field on `ProviderResult`), so it needs no calibration across their
scores. With k = 60, a vote at rank 10 still counts 0.87.

The first witness is the place's nomination, not agreement, so it's
subtracted, and two more witnesses earn the full 15%:

| Who named the place (all at rank 1) | Witnesses | Agreement |
|---|---|---|
| any one provider | 1 | 0 |
| two LLMs | 1.25 | 0.125 |
| all four LLMs | 1.75 | 0.375 |
| Google Places + an LLM | 2 | 0.5 |
| Google Places + Brave + an LLM | 3 | 1.0 (the cap) |

The cap stops a mediocre result from winning just because everyone mentioned
it. A provider naming a place twice votes once, at its better rank.

**Before you change this:** `test_agreement.py` pins the matching rules, the
independence weighting and the rank weighting. When you add a provider, add
it to `PROVIDER_KINDS` (a test fails until you do), and have it set `rank`.

### Duplicates

Without an extra step, a venue every provider named took one slot per mention
(one venue once held three of the top five). `_collapse_duplicates` runs after
scoring and before `top_k` and keeps one entry per resolved place: the
best-scoring copy, which keeps the agreement it earned. Namesakes the resolver
kept apart, such as two branches at different distances, are both listed.

---

## 7. The sponsored penalty (−0.20)

A flat deduction for any result with `sponsored=True`, no matter how well it
matches. **This is the thesis of the project.** A paid placement has to be
clearly better than the organic alternatives to reach the top.

### Detection

No live provider reports ads, so [sponsorship.py](../angel_filter/sponsorship.py)
infers them after the fan-out, before ranking. A result is flagged when its
URL goes through an ad network, carries an ad-click ID or a paid UTM tag, or
has affiliate tracking, or when its text discloses payment ("Sponsored ·",
"paid partnership", "#ad", "we may earn a commission"). A flag a provider set
itself is kept as it is.

Every flag records a `sponsored_reason`, which travels in the API payload, the
NLIP text reply (`[SPONSORED: ad-click tracking (gclid)]`), and the UI's
tooltip and demotion callout. A demotion is never a bare assertion.

The rules lean towards missing an ad rather than flagging an organic result,
because a false positive undermines the claim the project makes. That's why
"sponsored by" is not a rule: event listings use it constantly. How often
detection fires on real searches hasn't been measured; see
[KNOWN_ISSUES.md](KNOWN_ISSUES.md#2-measure-and-extend-sponsored-detection).

### The penalty after calibration

The penalty was sized when similarity was uncalibrated. Back then, an ad
needed a raw-cosine lead of 0.40 (0.20 ÷ 0.50) to make up the penalty on
relevance alone. That's wider than `nomic-embed-text`'s whole band for a
query, so it never happened: an ad could only climb on price, distance,
rating or agreement.

Now that similarity is calibrated (§2), an ad that's otherwise identical to an
organic result outranks it when its calibrated similarity is 0.40 higher. That
is 40% of the backend's band. With the provisional bounds, it's a raw lead of
0.16 cosine for Ollama, 0.18 for OpenAI, or 24% more of the query's words for
the keyword fallback. So relevance alone can now overcome the penalty, but
only by a wide margin. That fits the thesis: an ad has to be clearly better.

**The penalty stays at 0.20.** There's no labelled evaluation data to tune it
against, and lowering it needs the team's agreement anyway. Revisit it once
the bounds are measured. `test_similarity_calibration.py` pins the
break-even, so changing a weight or the penalty moves it visibly.

**Before you change this:** don't remove, reduce, or route around the penalty
without the team (and your mentor) agreeing. Several other numbers are sized
against it. For example, section 4 exists so that missing data can't erase
0.20 worth of difference.

---

## 8. Multi-turn conversations

NLIP messages carry a **conversation token**. The browser creates it, keeps it
in `sessionStorage` (so a new tab is a new conversation), and sends it with
every turn. `nlip_server` builds a new session object for every request, so
memory can't live on the session. It lives in
[conversation.py](../angel_filter/conversation.py), keyed by the token, and
expires after 30 minutes.

```
turn 1   "lunch spots under $20"     → budget $20, top result $16
turn 2   "cheaper than that"         → budget tightened, cheaper results
```

**The client decides whether a turn is a follow-up.** After a query, the UI
shows **New Search** and **Continue from Previous**, and sends the choice as a
`turn_mode` submessage. The server never guesses from wording, because
guessing goes wrong both ways: a new search containing "cheaper" looks like a
follow-up, and an unusually phrased follow-up looks like a new search. New
Search also throws away the token. If a client sends no `turn_mode`, the
server falls back to a phrase check. If it sends no token, it gets an ordinary
one-shot search, which is what keeps plain text-only NLIP clients working.

**Follow-ups are resolved in two ways, in order:**

1. **Fixed adjustments.** "cheaper", "closer", and "better rated" tighten the
   previous turn's limits. There's no model call, so they're predictable and
   testable offline. A follow-up must be short: a full sentence that happens
   to contain "cheaper" is a new search.
2. **Model fallback.** Anything else ("what about vegetarian options") goes to
   the providers with the recent turns prepended. It costs prompt tokens,
   which is why it only runs when the fixed adjustments don't match.

**A follow-up is measured from what the previous turn returned.** If the user
saw an $18 result under a $50 budget, "cheaper" means cheaper than $18.
Anchoring on the $50 nobody reached would barely change the results. The reply
also says what changed (`Refined: budget tightened to $8.00`), so the result
set never changes without explanation.

---

## 9. Server structure

### NLIP and the fallback app

[server.py](../angel_filter/server.py) tries to import `nlip_sdk` and
`nlip_server`. If that works, it builds the NLIP app (`POST /nlip/`) and adds
the HTTP routes. If not, it builds a plain FastAPI app with the same routes
plus `POST /query`. Both branches must expose the same routes, and
`test_route_parity.py` checks that. See [DEV_FALLBACK.md](DEV_FALLBACK.md).

The NLIP reply has two parts: a text summary for people, and a JSON
submessage holding the full ranking (scores, axes, sponsored flags) for
agents. The input is read by submessage label, not flattened into one string,
so a preference never leaks into the query text.

We use the upstream NLIP libraries as they are. **Don't fork or patch them.**

### The /health override

`nlip_server.setup_server()` adds its own `/health`, which returns a bare
`{"status": "healthy"}`. FastAPI uses the first matching route, so declaring
ours afterwards would never be reached. `_drop_route` removes upstream's
`/health` before we declare ours. Upstream's `/health/live` and
`/health/ready` are left alone.

### Cost limits (there is no login)

Every search spends provider credit, and there is no login (designing one is
[starter task #1](KNOWN_ISSUES.md#1-design-and-build-login-and-access-control)).
[limits.py](../angel_filter/limits.py) applies two limits to both query
routes: a sliding-window rate limit per client IP, and a daily cap across all
callers. `/query` gets them through a FastAPI dependency. `/nlip/` belongs to
`nlip_server`, so the same check runs as middleware matched to that exact
path. A rejected request never reaches the providers and doesn't count
against the daily cap.

The client IP comes from the socket unless `ANGEL_TRUSTED_PROXY_HOPS` says
how many reverse proxies to trust. Then it's read from that position in
`X-Forwarded-For`, counting from the right, because the entries to the left
were written by the caller and can't be believed.

**Before you change this:** any new route that triggers provider calls has to
go through these limits. `tests/test_limits.py` covers both routes.

### State

The query cache, conversation memory, rate limiter, daily counter, and the
venue and locality geocode caches all go through one async store,
[state.py](../angel_filter/state.py). It's in-process memory by default and
Postgres when `ANGEL_DATABASE_URL` is set (Supabase's free tier is the
documented option). Every entry has an expiry: cache entries 3 hours,
conversations 30 minutes after their last turn, a day's counter 2 days,
geocodes 30 days. Postgres has no key expiry of its own, so expired rows are
never returned, and the app deletes them every 10 minutes.

- **The rate limit and daily cap are safe across workers.** A rate-limit hit
  takes a per-key advisory lock while it counts and inserts, and the daily cap
  increments in one statement and undoes a rejected request, so two workers
  can't both take the last slot. A test fires 20 simultaneous requests at 4
  workers and checks exactly 5 get through.
- **A database outage never fails a search.** Each operation falls back to an
  in-process store, which is the old behaviour, and retries the database after
  30 seconds. `/health` reports `"reachable": false`. Tests switch the fallback
  off, so a broken backend fails them instead of hiding.
- **The tables live in their own `angel_state` schema**, with row-level
  security on. Supabase serves the `public` schema through its Data API, and
  query history must not be readable with a project's public API key.
- **Venue coordinates are keyed by the user's rough area as well as the
  title.** The lookup is biased towards the user, so "Joe's Pizza" near
  Manhattan and near LA are different places, and a shared cache must not mix
  them up.
- **Conversation tokens are hashed before becoming keys**, because the client
  chooses them.

**Before you change this:** tests run on both backends. CI starts a throwaway
Postgres and runs the suite a second time with `ANGEL_TEST_STORE=postgres`,
and `tests/test_state.py` holds the two backends to the same behaviour.
