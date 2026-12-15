# Reproducing the exploratory checks

Run from the `paired-replay/` directory with Python assertions enabled. First [install the dependencies and prepare the NYC fixture](../../README.md). The measured host used Python 3.10.12, Faiss CPU 1.15.0, NumPy 2.2.6 and SciPy 1.15.3. The replay also needs threadpoolctl. Preparing the Chicago data requires pandas. See [environment.json](logs/environment.json) for the measured kernel digests.

Keep the original v4 logs and verification file under `results/`, the NYC fixture in `data/tlc2025.npz` and the Chicago manifest in `data/divvy-v4-manifest.json`. The Chicago inputs are the official Divvy monthly files for January, April, July and October 2024. Preparation downloads missing files and checks the manifest. Reuse a local cache with `divvy-v4.npz` when available.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cache="$PWD/cache/divvy"
study=exploratory/scale_readers
python3 scripts/prepare_divvy_v4.py --cache "$cache"
```

## Rerun in a fresh directory

```bash
out=$(mktemp -d)
python3 -u "$study/study.py" --cache "$cache" --out "$out/logs"
python3 -u "$study/audit.py" --cache "$cache" --folder "$out" --jobs 6
python3 -u "$study/calibrate.py" --cache "$cache" --folder "$out" --jobs 6
printf '%s\n' "$out"
```

The two generators refuse to replace existing raw logs. The audit recomputes CSVs in the specified output directory. Exact neighbor checks use parallel float64 distance computations outside the timed sections. Reduce `--jobs` on smaller hosts. Elapsed times and derivative cost rankings can change.

## Verify the existing logs separately

```bash
check=$(mktemp -d)
ln -s "$PWD/$study/logs" "$check/logs"
ln -s "$PWD/$study/calibration_logs" "$check/calibration_logs"
python3 -u "$study/audit.py" --cache "$cache" --folder "$check" --jobs 6
python3 -u "$study/calibrate.py" --cache "$cache" --folder "$check" --jobs 6 --verify-only
for f in audit.json costs.csv pairs.csv readers.csv calibration.csv panel_change.csv
do
    cmp "$study/$f" "$check/$f" || exit 1
done
```

## Reading the files

- `logs/*workload*` stores exact neighbor IDs, queries and active cutoffs. Each method file records search IDs, counts, batch times, update costs and the individual reader measurements.
- `costs.csv` holds policy costs. In `pairs.csv`, filter on `requests_per_update=1024` for full panels. Smaller values are nested prefixes of measured batches. `origin=v4` reads the original logs, and `matched` denotes the new observed-order replay. A saving requires `both=True` and `delta_C_ms<0`. `delta_CV_ms` charges validation too. Distance counts exclude centroid selection.
- `readers.csv` records one block for a given city, scale, policy, seed and reader count. Each block has 1,024 searches and 128 warm-ups across all clients. QPS uses the elapsed interval from the first reader starting to the last ending. Latency is measured around each in-process call. The modes reuse the final panel and alternate their execution order.
- `panel_change.csv` compares the original and matched fifth round in Chicago. Validation misses count missing top-ten IDs across 256 requests. The original and matched panels can overlap. The count of identical positions differs from set overlap.
- `calibration_logs/` and `calibration.csv` contain a separate, post-hoc diagnostic. All panels within one seed are disjoint and exclude all query records used by either five-round run for the same seed. Cross-seed overlap is allowed. Each record selects a budget from a fresh validation panel and shares a fixed v4 test set with the other panels of that seed. At each distinct selected budget, the diagnostic uses the median of three full test passes. The hybrid estimate adds that median to the original v4 insertion and maintenance costs and the first four original test costs. It excludes validation. These rows reuse measured components and cannot count as independent full replays.
