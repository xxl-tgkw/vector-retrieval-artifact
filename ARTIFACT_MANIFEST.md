# Vector retrieval artifact manifest

## Spatial and temporal experiments

[Paired replay](paired-replay/README.md) is the entry point for the two-city experiment. Its own [checksums](paired-replay/SHA256SUMS) cover the scripts, workload definitions, recorded results and data manifests. The observation unit for cost comparisons is a policy and seed on one update history. Each alternative serves 5,120 distinct held-out trips in five updates. The margin rule doubles the selected probe count up to the grid maximum. Full logs are available for these 48 runs.

| Evidence | Location |
|---|---|
| Figure 4 request prefixes | [Plot](paired-replay/scripts/plot_prefix_costs.py), [input](paired-replay/exploratory/scale_readers/pairs.csv), [raw batch check](paired-replay/scripts/check_prefix_costs.py) |
| Spatial costs and native logs | [Table 2 check](paired-replay/scripts/check_spatial_costs.py) and [guide](paired-replay/docs/enhancement-v4/controls.md) |
| Chicago timing repeats and NYC 1M radius queries | [Protocol](paired-replay/exploratory/decision/PROTOCOL.md) and [checked summary](paired-replay/exploratory/decision/summary.json) |
| NYC taxi and Chicago bicycle source hashes | [NYC](paired-replay/data/tlc2025-manifest.json) and [Chicago](paired-replay/data/divvy-v4-manifest.json) |
| Active sets, queries and returned IDs | [Recorded workloads and runs](paired-replay/results/fresh_v4/) |
| Calibration, recall and charged operations | [Ledgers](paired-replay/results/fresh-v4-ledgers.json) and [summary](paired-replay/results/fresh-v4-summary.json) |
| Independent exhaustive checks | [NYC](paired-replay/results/oracle-tlc-v4.json) and [Chicago](paired-replay/results/oracle-divvy-v4.json) |
| Repeated demand and its limits | [Timing diagnostics](paired-replay/results/repeat-diagnostics-v4.json) and [interpretation](paired-replay/docs/enhancement-v4/claims.md) |

The Chicago input consists of four nonconsecutive months. Rebuild the features from the official archives according to the source license. Verification against the saved neighbor lists can run without the original trip files. A full independent reconstruction needs the public downloads. The repeated-panel studies are summarized here and have a different request schedule.

## Matched corpus sizes and validation sensitivity

The [follow-up study](paired-replay/exploratory/scale_readers/README.md) includes the raw matched-run logs, new validation panels, scripts, per-seed totals and read-only client measurements. Its [reproduction guide](paired-replay/exploratory/scale_readers/REPRODUCE.md) separates complete replays from estimates that reuse earlier timing components. Verify the root checksums and then run the nested checksum command from inside `paired-replay/`.

## Earlier evidence

The historical image-vector study includes a 105-job validation matrix and two 15-job query-alignment follow-ups. Additional runs comprise 180 reference, 18 public, 48 sensitivity and 18 scale observations. Their settings and evidence boundaries are listed in the [root guide](README.md).

The semantic extension is a separate 80-index-run matrix in results/semantic_v1. It
uses public ANN-Benchmarks GloVe-100 word vectors, ten seeds, matched shifted and
shuffled arrival orders, Faiss Flat/IVF/HNSW, and three search budgets per approximate
policy. Results are reported separately from the Fashion-MNIST study. The normalized pool is supplied in data/semantic_glove/pool.npz;
the original 485 MB HDF5 is not redistributed. Source and preprocessing details are
in data/semantic_glove/SOURCE.md and manifest.json.

The lifecycle extension is stored in results/lifecycle_v4 (20 runs, five seeds). It
checks staged insert/delete visibility, commit and rollback state transitions,
lock-protected concurrent query/update publication, and serialize/reload checksums.

The document-semantic extension is in results/hotpot_semantic_v1 (24 runs: three seeds,
two paired arrival orders and four Faiss policies). The 100k-vector, 384-dimensional matrix can be regenerated from title-prefixed HotpotQA context sentences using `scripts/prepare_hotpot_semantic_data.py`. The matrix is excluded from this snapshot. The file `data/semantic_hotpot/queries.json` preserves 512 source-question IDs and supporting-title metadata.
The manifest records the cached HotpotQA source hash and the Apache-2.0
all-MiniLM-L6-v2 encoder hash. This validates text/document retrieval, but is not an
agent trajectory, end-to-end RAG answer benchmark, or production timestamp trace.

The CONDA input materializer (`scripts/prepare_conda_inputs.py`) reconstructs the
same corpus hashes from the public GloVe HDF5, and `scripts/score_conda_native.py`
recomputes validation/test recall from each saved native response stream.

External validation layers are stored separately from the primary evidence: the
100k and 250k GloVe scale checks are in results/semantic_scale_100k_v2 and
results/semantic_scale_250k_v2 (three seeds each), and the 40-run rebuild-frequency
sensitivity is in results/semantic_rebuild_sensitivity_v1 (five seeds). These runs
use the same public source and exact checkpoint ground truth but are not pooled into
the ten-seed mechanism statistics.

The million-vector dynamic extension is in results/semantic_1m_dynamic_v3. It contains
six jobs (shifted/shuffled orders × fixed IVF, rebuilt IVF, and HNSW), 800k initial
vectors, five 40k insertion rounds, 64 validation and 64 held-out test queries, raw
event summaries and verification.json. The table generator reads the stored raw.json. Full workload files for this historical run can be regenerated using `scripts/run_dynamic_1m.py`. Native dynamic-index evidence is in results/native_dynamic_v1.
It includes the FreshDiskANN/DiskANN C++ dynamic-memory run at commit
78256bbab4685e1774e78d331e081a153be26823 (1M final vectors, both arrival orders and
all four validation budgets) and an official SPFresh/SPANN build--update--search run
at commit 5893eb61ee3b18610b6b00f1939be7dae1af8904 using
SPFRESH_SPDK_USE_MEM_IMPL=1. The SPFresh run is an in-memory native stress result,
not an NVMe latency measurement; the host has no NVMe controller. Raw logs,
configurations, source runner, compatibility patch, summaries, and SHA256SUMS are
included. The complete scope and hardware boundary are documented in native_probe.md.
It also includes native CONDA runs at commit
4117a4e38938aa0ff583c0c7c1beb5bb465e5b4b on the same 1M paired replay.  CONDA's
aggregate BatchSearch timing is kept separate from per-query p95 metrics.  UBIS is
recorded as `not_run` in `ubis_probe.md`: the public paper/source bundle exposes no
implementation or update API, so the coverage table contains no substituted UBIS
number.

## Historical input data

Fashion-MNIST has 60,000 training images, 28×28 grayscale coordinates. Pixel values
are divided by 255; labels are unused. Cache: data/fashion_train_images.gz.
SHA-256: 3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84

Upstream: https://github.com/zalandoresearch/fashion-mnist

Original endpoint:
http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/train-images-idx3-ubyte.gz

The supplied cache supports offline reproduction. The audited loader verifies its
checksum, IDX header and complete payload. The upstream MIT notice is retained in
data/FASHION_MNIST_LICENSE.txt. Citation: Xiao, Rasul and Vollgraf, arXiv:1708.07747.
Digits is bundled with scikit-learn; clustered vectors use a deterministic generator.

## Historical protocol provenance

Each audited run has environment.json, workload_0.json through workload_4.json,
events.jsonl and raw.json. Workload files preserve source IDs, role hashes and exact
neighbors. Event logs preserve insertion/rebuild/query durations, returned IDs and recall.
Initial build and warmup do not enter service work. Queueing is not measured.

The historical validation_v3 metadata still says disjoint-interleaved-v2. That string
was not updated when drift was applied and does not identify the transformation.
The exact v3 runner snapshot is scripts/protocol_snapshots/validation_v3.py, SHA-256:
eac92abbd11cb66dc27081095aed1149e6260f4350b3bf7239181b1b2b1c8d2e
This matches environment.json and applies update mean shift 0.5 / query mean shift 0.175.
The independent checker reconstructs those vectors and verifies ground truth.
validation_v2 remains a separate no-drift run. The current v4 runner explicitly saves
drift and query shift factor.

## Historical environment and hash ledgers

Python 3.10.12; NumPy 1.26.4; SciPy 1.15.3; scikit-learn 1.7.2; Faiss CPU 1.15.0;
Matplotlib 3.10.9; threadpoolctl 3.6.0. See requirements-tested.txt.
Host: Intel Xeon Platinum 8255C, 10 exposed virtual CPUs. Audited libraries use one
thread. Legacy runs lack equivalent thread manifests and are not interchangeable timings.

- results/validation_audit.json hashes all audited source outputs, verifies 135 jobs,
  and supplies exposure summaries and four exploratory follow-up comparisons.
- results/ground_truth_verification.json records an independent SciPy float64 check
  of all 6,000 saved exact neighborhoods and hashes the workload files.
- results/audited_statistics.json hashes its two inputs and contains eight primary
  exploratory comparisons with exact and Holm-adjusted p values.
- results/semantic_1m_dynamic_v3/verification.json audits six jobs and 30 update events.
- The root SHA256SUMS covers files outside paired-replay and the nested checksum file. Verify paired-replay/SHA256SUMS from its own directory.

New timing and elapsed-time hashes need not match. Deterministic neighborhoods and
quantities regenerated from a fixed result snapshot should agree.

## Scope

The earlier image, word and sentence experiments test different representations. The lifecycle checks exercise process-local locking and persistence. They do not establish crash recovery or distributed throughput. The controlled arrival schedules provide no record of production search demand. See the [scope of the current replay](paired-replay/docs/enhancement-v4/claims.md).
