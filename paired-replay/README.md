# Paired replay of spatial vector index maintenance

This compact research artifact contains all 48 one-pass IVF runs and 12 workload logs, the trip-data preparation scripts, environment settings, summaries, verification scripts, and both cost plot generators. It also includes summary evidence for the earlier repeated-demand and operational experiments. The older root-level release describes a different experiment set.

## Figure 4 in one command

With Python 3.10 and Matplotlib 3.10.9 installed, run from this directory.

```bash
python3 scripts/plot_prefix_costs.py
```

The [plot script](scripts/plot_prefix_costs.py) reads the supplied [pairs.csv](exploratory/scale_readers/pairs.csv), checks all 24 original Chicago cells for each cost rule and creates `assets/prefix_costs.pdf`. It needs no trip downloads, native index installation or pre-existing output directory. The selected rows have origin v4, city divvy and size 1000000. Only pairs that meet the target at all five updates can win. Negative differences favor rebuilding. Prefixes of a given seed reuse the same batches.

### Audit the figure, spatial access paths and new checks offline

```bash
python3 scripts/check_prefix_costs.py
python3 scripts/check_spatial_costs.py
python3 exploratory/decision/audit.py
```

These checks use the standard library and the supplied logs. Run with Python assertions enabled. The first script recomputes all 48 primary prefix pairs and 96 cost differences from the original runs. The second checks mask equality and Table 2 costs. The third checks the [three Chicago timing repeats and NYC 1M radius replay](exploratory/decision/README.md). See the [spatial and native guide](docs/enhancement-v4/controls.md) for the supporting R-tree, Quake and CrackIVF experiments.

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
