# Matched corpus sizes, calibration and concurrent readers

Start with the [reproduction guide](REPRODUCE.md). The [main replay](../../README.md) uses distinct queries across five checkpoints. The following exploratory checks address three separate questions.

## What changes with corpus size?

The [paired costs](pairs.csv) compare fixed and rebuilt IVF in completion order. Filter to `requests_per_update=1024` for complete panels. The smaller request counts are prefixes of the same measured batches. A win requires both policies to sustain mean Recall@10 of at least 0.999 at every checkpoint and rebuilding to cost less over all five updates.

| Replay | Corpus | Mean added update work (ms) | Mean search work saved (ms) | Wins |
|---|---|---:|---:|---:|
| Primary | NYC 100k | 218.9 | 42.6 | 0/3 |
| Primary | Chicago 1M | 638.1 | 1,132.9 | 2/3 |
| Matched | NYC 100k | 222.8 | 41.4 | 0/3 |
| Matched | Chicago 100k | 233.3 | 11.0 | 0/3 |
| Matched | NYC 1M | 612.1 | 224.3 | 1/3 |
| Matched | Chicago 1M | 637.1 | 1,282.2 | 3/3 |

The matched replays share query identities within each city by taking the earlier completion cutoff. The [last Chicago panel](panel_change.csv) differs from the primary replay. Timing order also differs. Retain both result sets when interpreting the change in wins. Corpus size, batch size and list occupancy vary together.

## Can validation affect the estimated ranking?

For each Chicago seed, 16 disjoint validation panels select budgets on the same final indexes and test identities. Each estimate keeps the original insertion and maintenance costs and first four test costs, substituting the median of three timings for the last search. The [panel estimates](calibration.csv) favor rebuilding in 16, 8 and 15 of the 16 panels respectively. They share test measurements within a seed and exclude calibration time.

## How does read concurrency affect timing?

The [48 measurement blocks](readers.csv) cover the two sizes, two cities, two policies, three seeds and one or four synchronous readers. Each block serves 1,024 individual searches after 128 warm-ups. All blocks returned the same IDs as their corresponding batched calls. The final indexes are read-only. The study excludes concurrent writes and network queues.

The [audit record](audit.json) covers 24 matched runs and 76,800 exact queries. The checker records 49 ties at the top-ten boundary within numerical tolerance. Recall uses the stored set of ten IDs. The additional calibration check evaluates 12,288 validation queries. Trip completion times constrain availability. Query schedules and refresh decisions are experimental controls.
