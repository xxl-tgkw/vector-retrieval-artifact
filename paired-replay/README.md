# Paired replay of spatial vector index maintenance

This compact research artifact contains all 48 one-pass IVF runs and 12 workload logs, the trip-data preparation scripts, environment settings, summaries, verification scripts, and the cumulative-cost plot generator. It also includes summary evidence for the earlier repeated-demand and operational experiments. The older root-level release describes a different experiment set.

## Check the recorded results without downloading trip history

Use Python 3.10, install the pinned packages in requirements.txt, and run from this directory.

```bash
sha256sum --check SHA256SUMS
mkdir -p assets
python3 scripts/analyze_fresh_v4.py
python3 scripts/plot_fresh_v4.py
```

The analysis rechecks hashes of the workloads against the supplied exhaustive verification records, checks all returned identifiers and hits, reconstructs selections and costs and writes the fresh-v4 ledgers and table. The plot shows cumulative rebuilt minus fixed work in seconds. Raw times are milliseconds. Each alternative has 5,120 distinct held-out trip records across five updates. Validation and held-out records never cross roles in a replay. Implementations, budgets and histories share panels for comparison.

## Independently rebuild exact truth

Download the public data using the included acquisition scripts. The Chicago input consists of four official archives for January, April, July and October 2024. City of Chicago data are subject to the [Divvy data license](https://divvybikes.com/data-license-agreement). The original archives and derived Chicago vectors are not redistributed. Preparation verifies the source and array digests against data/divvy-v4-manifest.json. NYC sources and digests are recorded in data/tlc2025-manifest.json.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TLC_SOURCE_DIR="$PWD/cache/tlc"
python3 scripts/acquire_tlc.py
python3 scripts/prepare_tlc.py
python3 scripts/prepare_divvy_v4.py --cache "$PWD/cache/divvy"
python3 scripts/check_oracles_v4.py --cache "$PWD/cache/divvy" --jobs 4
python3 scripts/analyze_fresh_v4.py
```

The exhaustive verifier recomputes all 76,800 top-ten boundaries and checks disjoint roles, paired panels, completion times and active membership. For new timings, work in a separate copy, move results/fresh_v4 aside and run `python3 scripts/run_fresh_v4.py --cache "$PWD/cache/divvy"` before repeating the oracle and analysis steps. Existing logs are resumed. Regenerating a gzip file changes its archive hash. Check the supplied checksums before regeneration.

## Scope

Read docs/enhancement-v4/protocol.md and docs/enhancement-v4/claims.md before interpreting the cost ratios. Event chronology is observed. Actual ANN requests, ingestion latency and service maintenance decisions are unavailable. The separate repeated-demand runs are summarized here. Their raw logs, native dependencies and older supporting archives are in the full offline companion, outside this compact repository snapshot.

## Matched sizes and validation samples

The [follow-up guide](exploratory/scale_readers/REPRODUCE.md) covers the two sizes, read-only clients and validation panels. Prepare the NYC fixture as described above before running that guide. The panel estimates reuse costs and are separate from the original and matched full replays.
