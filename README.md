# Vector Retrieval Artifact

## Reproduce Figure 4

Run this single command from the repository root with Python 3.10 and Matplotlib 3.10.9 installed.

```bash
python3 paired-replay/scripts/plot_prefix_costs.py
```

The [script](paired-replay/scripts/plot_prefix_costs.py) reads [pairs.csv](paired-replay/exploratory/scale_readers/pairs.csv) and writes `paired-replay/assets/prefix_costs.pdf`. It runs offline. To recompute every prefix and quality check from the original batches, run `python3 paired-replay/scripts/check_prefix_costs.py`. The [spatial costs](paired-replay/docs/enhancement-v4/controls.md) and [additional timing and radius checks](paired-replay/exploratory/decision/README.md) have separate offline checks.

## Two-city evaluation

Start with [the spatial and temporal replay](paired-replay/README.md). This study compares the cost of maintaining a vector index with the cost of searching more partitions while trips continue to arrive.

## New York and Chicago

The [matched-size and calibration study](paired-replay/exploratory/scale_readers/README.md) adds 24 replays, 48 validation panels and 48 read-only measurement blocks. See the [paired costs](paired-replay/exploratory/scale_readers/pairs.csv), [calibration estimates](paired-replay/exploratory/scale_readers/calibration.csv), [reader timings](paired-replay/exploratory/scale_readers/readers.csv) and [audit record](paired-replay/exploratory/scale_readers/audit.json). The matched study changes the last Chicago panel. Its estimates and timings are reported separately from the original experiment below.

The [evidence map](paired-replay/docs/enhancement-v4/claims.md) describes how to interpret the results. The [protocol](paired-replay/docs/enhancement-v4/protocol.md) defines query selection, update order and calibration. The 48 runs cover two datasets, two arrival orders, four IVF policies and three seeds. Public records establish when trips ended. Query schedules are experimental controls.

- [Verification record](paired-replay/results/fresh-v4-verification.json) covers 60 active states, 76,800 exact-neighbor queries and 928,000 returned-query checks.
- [Summary CSV](paired-replay/results/fresh-v4-summary.csv) reports held-out quality and service work in milliseconds.
- [Per-seed ledgers](paired-replay/results/fresh-v4-ledgers.json) give the underlying update, search and calibration costs.

To reproduce the table and figure from saved results, run these commands in a fresh Python 3.10 environment from the repository root.

```bash
cd paired-replay
sha256sum --check SHA256SUMS
python3 -m pip install -r requirements.txt
mkdir -p assets
python3 scripts/analyze_fresh_v4.py
python3 scripts/plot_fresh_v4.py
```

The [reproduction guide](paired-replay/README.md) explains how to fetch the public sources and independently recompute exact neighbors. The download step is only needed for reconstructing the trip inputs and running new searches.

## Earlier experiments

The root-level `data/`, `scripts/` and `results/` directories preserve separate benchmark studies. Their environment and measurements differ from the two-city replay. See the [artifact manifest](ARTIFACT_MANIFEST.md) for data provenance and scope.

Use a separate working copy and environment for the commands below. Start in the repository root. Check the supplied hashes before regenerating outputs.

```bash
sha256sum --check SHA256SUMS
python3 -m pip install -r requirements-tested.txt
python3 scripts/verify_native_dynamic.py
python3 scripts/verify_semantic_lifecycle.py --input results/lifecycle_v4
```

The [native checks](results/native_dynamic_v1/) cover the structure of saved response files. Recomputing semantic recall from the source vectors requires the inputs listed in the manifest. The stored [validation audit](results/validation_audit.json) covers 135 jobs and 42,750 measured searches. The independent [ground-truth check](results/ground_truth_verification.json) covers 6,000 saved neighbor sets.

### Timing and query alignment

Use a **fresh output directory** for each run. Existing results are protected. Run timing commands sequentially. Faiss/OpenMP/BLAS use one thread.

~~~bash
python3 scripts/run_validation.py --output results/reproduction_ratio --seeds 5
python3 scripts/run_validation.py --output results/reproduction_align100 --seeds 5 --ratios 40 --query-shift-factor 1.0 --methods faiss_flat faiss_ivf_static faiss_ivf_rebuild
python3 scripts/run_validation.py --output results/reproduction_align150 --seeds 5 --ratios 40 --query-shift-factor 1.5 --methods faiss_flat faiss_ivf_static faiss_ivf_rebuild
python3 scripts/summarize_validation.py --input results/reproduction_ratio
~~~

These reproduce the workload with the current metadata format. The exact v3 source is
`scripts/protocol_snapshots/validation_v3.py`. Its hash matches the original environment. Use `scripts/run_validation.py` for new runs. This runner computes ground truth only for the largest requested query prefix and preserves the original sampling and perturbations.

### Semantic retrieval and index maintenance

The 80-run semantic study uses GloVe-100. See [source preparation](data/semantic_glove/SOURCE.md) for the original 485 MB input. The pilot uses a separate seed. Run the following commands in a new working copy after moving the supplied results for this study aside.

~~~bash
python3 scripts/run_semantic.py --output results/semantic_v1 --seeds 0 1 2 3 4 5 6 7 8 9
python3 scripts/analyze_semantic.py --input results/semantic_v1
python3 scripts/verify_semantic_truth.py --input results/semantic_v1
~~~

The separate scale check uses 100k and 250k vectors, three seeds and 128 held-out queries. Download the full GloVe HDF5 file to `data/semantic_glove/glove-100-angular.hdf5` and check the source hash in the data guide before running this extension.

~~~bash
python3 scripts/run_semantic_scale.py --output results/reproduction_scale_100k --sizes 100000 --seeds 0 1 2 --nq 128
python3 scripts/run_semantic_scale.py --output results/reproduction_scale_250k --sizes 250000 --seeds 0 1 2 --nq 128
~~~

The rebuild-frequency sensitivity uses five seeds and compares fixed, period-four,
period-two and every-round schedules.

~~~bash
python3 scripts/run_semantic_rebuild_sensitivity.py --output results/reproduction_rebuild_frequency --seeds 0 1 2 3 4
python3 scripts/verify_external_validation.py \
  --scale100 results/reproduction_scale_100k \
  --scale250 results/reproduction_scale_250k \
  --schedule results/reproduction_rebuild_frequency
~~~

The one-million-vector extension uses 800k base vectors and five 40k update rounds.
It compares fixed/rebuilt IVF and HNSW under the same shifted/shuffled arrival orders,
with 64 validation and 64 held-out test queries.

~~~bash
python3 scripts/run_dynamic_1m.py --output results/reproduction_1m_dynamic --seeds 0 --nq 128
python3 scripts/verify_dynamic_1m.py --input results/reproduction_1m_dynamic
~~~

The [native logs](results/native_dynamic_v1/) cover FreshDiskANN and CONDA at one million vectors. SPFresh uses the in-memory backend on 6,000 vectors. These measurements cover host memory only. See the [native configuration](results/native_dynamic_v1/native_probe.md) and [UBIS coverage note](results/native_dynamic_v1/ubis_probe.md).

The following commands regenerate the CONDA input streams and rescore the saved responses using the public GloVe HDF5 file.

~~~bash
python3 scripts/prepare_conda_inputs.py --output /tmp/conda-shifted --order shifted
python3 scripts/score_conda_native.py --inputs /tmp/conda-shifted \
  --results results/native_dynamic_v1/conda_shifted
~~~

The lifecycle extension is a separate five-seed, 20-run check of staged inserts and
deletes, commit/rollback visibility, synchronized concurrent reads, and persistence. Move the supplied `results/lifecycle_v4/` aside in a working copy before running the example.

~~~bash
python3 scripts/run_semantic_lifecycle.py --output results/lifecycle_v4 --seeds 0 1 2 3 4
python3 scripts/analyze_semantic_lifecycle.py --input results/lifecycle_v4
python3 scripts/verify_semantic_lifecycle.py --input results/lifecycle_v4
~~~

The additional document-semantic fixture is prepared from the cached public HotpotQA
validation split and the Apache-2.0 all-MiniLM-L6-v2 encoder. It uses 100k title-prefixed
context-sentence vectors, 80k initial vectors, five 4k updates, 256 fixed queries and
three seeds. Move the supplied `results/hotpot_semantic_v1/` aside in a working copy before running the example.

~~~bash
python3 scripts/prepare_hotpot_semantic_data.py
python3 scripts/run_hotpot_semantic.py --output results/hotpot_semantic_v1 --seeds 0 1 2
python3 scripts/analyze_hotpot_semantic.py
~~~

HotpotQA is a document-semantic protocol validation, not an agent trajectory, a RAG
answer-quality benchmark, or a production timestamp trace. The primary semantic run
uses GloVe word embeddings. Shifted
and shuffled conditions contain the same base membership, update membership, final
vectors, and held-out query IDs; only update arrival order changes. Budget measurements
share one index per run. The arrival sequences are controlled permutations of public vectors.
The scale and rebuild-frequency runs are external validation layers. Their raw outputs
are retained separately and are not pooled with the ten-seed semantic mechanism tests.

### Historical results

| Source | Jobs | Interpretation |
|---|---:|---|
| results/validation_v3 | 105 | Disjoint rows; drift 0.5; factor 0.35; seven policies; five seeds; ratios 10/40/160 |
| results/validation_alignment_100 and _150 | 30 | Same IDs and updates; factors 1 and 1.5; three native Faiss policies; q40 |
| results/raw.json | 180 | Legacy phased runs; indexed query sources; modulo-250 rebuild fires only at 500 |
| results/public_run2/fashion_interleaved.json | 18 | Legacy public interleaving; indexed query sources; rebuild rounds 2/4 |
| results/sensitivity.json | 48 | Seed-level legacy grid; periods 250/500 give the same schedule; no maintenance timing |
| results/scale.json | 18 | 6k/12k/24k timing diagnostics; indexed query copies; no larger held-out quality claim |
| results/semantic_scale_100k_v2 and _250k_v2 | 36 | 100k/250k GloVe scale validation; three seeds; 128 official queries; not pooled |
| results/semantic_rebuild_sensitivity_v1 | 40 | Five-seed rebuild-frequency sensitivity; fixed/period-4/period-2/every-round schedules |
| results/hotpot_semantic_v1 | 24 | Three-seed HotpotQA document-semantic extension; 100k 384-d vectors; not pooled with GloVe mechanism tests |


See [table generation](paper/README.md) for optional analysis outputs. The repository snapshot includes code, data descriptors, logs and checksums. Manuscripts are distributed separately.
