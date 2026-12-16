# Additional timing and spatial checks

Run these commands from the replay directory containing `scripts/`. Python 3.10 or later is required. Leave assertions enabled.

```bash
python3 exploratory/decision/audit.py
```

The offline check reads saved results, tests the calibration stopping rule, checks the returned IDs against the supplied exact neighbors and recomputes the 96 paired comparisons. For Chicago it also compares the returned IDs and distance counts with the original runs. It checks the two NYC policies against the same queries from the 1M matched replay. The CSV reports durations in milliseconds. Positive deltas mean that rebuilding costs more. Empty first crossings indicate no qualifying saving through 1,024 requests. C includes U (insertion, filter maintenance and rebuilding), P (filter preparation) and Q (search). V adds calibration, including filter preparation for each call. The number of queries at a tied tenth-neighbor boundary counts validation and test queries across the three NYC panels. We use the stored exact IDs for scoring.

For new timings, follow the main guide to prepare the NYC inputs and the Divvy cache. Install the pinned packages including Rtree. Use a new output directory. The NYC oracle exhaustively scans the eligible records in float64 and checks each active zone mask against the direct coordinate predicate. Each NYC request has its own mask. Chicago retains the original global batches, validation calls and randomized test budget order, recording the selected margin test budget. Run the measurements without other benchmarks or software builds.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
python3 exploratory/decision/replay.py --out "$out/logs" --cache "$PWD/cache/divvy"
python3 exploratory/decision/audit.py --logs "$out/logs" --out "$out"
```

These follow-ups use the panels and rules in [the design](PROTOCOL.md). They share requests with the earlier experiments. Elapsed work and the first observed savings may vary. Only the original paired ledger is used for Figure 4.
