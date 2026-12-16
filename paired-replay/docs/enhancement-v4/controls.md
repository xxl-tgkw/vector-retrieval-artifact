# Spatial access and native controls

Run from the replay directory with Python 3.10. The eight pairs of raw spatial files in `results/spatial_paths_v2` and `results/zone_bitmap_v2` include per-query identifiers, returned IDs, mask digests and timings. The offline script checks identical masks, returned IDs, recall and budgets across four access paths, and recomputes the reported quantities.

```bash
python3 scripts/check_spatial_costs.py
```

Divide the mean C of the scan by the mean C of the zone R-tree plus bitmaps at the same size and update mode. For append the ratios are 7.043 and 13.808. C includes selector updates, mask preparation, insertion and selected searches. Initial build and validation are excluded. The 100k test recall of 0.9856 misses the 0.99 validation target. This comparison holds achieved quality fixed. It does not award a quality-qualified policy win.

## Regeneration

Use a separate working copy. Prepare NYC as in the main guide and install the requirements including Rtree. The following commands generate the common inputs for the spatial and Quake controls. The native builds can be slow. Finish all builds before collecting timings.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 scripts/run_operational.py --scale 100000 --seeds 3 --policies ivf_fixed
python3 scripts/run_operational.py --scale 100000 --seeds 3 --retention --policies ivf_fixed
python3 scripts/run_operational.py --scale 1000000 --seeds 2 --policies ivf_fixed
```

The runners resume existing logs. In the working copy, move the relevant result directories listed below to a backup location before rerunning them.

- Spatial controls use `spatial_paths_v2` and `zone_bitmap_v2`. Run `python3 scripts/run_spatial_paths_v2.py` followed by `python3 scripts/run_zone_rtree_bitmap_v2.py`.
- Quake uses `quake_tlc_100000`, `quake_tlc_1000000`, `quake_retention` and `quake_fair_v2`. Install the matching CPU build of PyTorch 2.10.0, git, ripgrep, C++ build tools, OpenBLAS and Python headers. Run `bash scripts/build_quake.sh` for the pinned CPU bindings. Then run `python3 scripts/run_quake_tlc.py` with each scale, seed and retention combination above, omitting the policies option. Run `python3 scripts/run_quake_fair_v2.py` for the frozen comparison.
- CrackIVF uses `crack_operational_v1` on a frozen NYC corpus. Clone [the upstream source](https://github.com/mageirakos/crack-ivf-vldb) and check out `d16c8c20734f009371efa3be03a9b1319ea0aa41`. Export CRACK_SOURCE_DIR as its absolute path and set SWIG_EXECUTABLE and SWIG_LIB to a matching SWIG 4.x binary and library directory. Install CMake and OpenBLAS headers. Run `bash scripts/build_crack.sh`, then `python3 scripts/run_crack_operational.py`. Use a separate process from stock Faiss. The longer frozen-demand controls are summarized in `results/enhancement-v2-summary.json`. Regenerate them with `python3 scripts/run_amortization_v2.py --tail-requests 32768` and again with 131072. The raw repeated tails are in the full offline archive.

The measured scripts and raw logs remain separate from installed third-party implementations. The timing ratios for the initial 100k append matrix are descriptive because the CrackIVF build overlapped part of that matrix. The spatial comparison above and both one-pass figures were measured after the build completed.
