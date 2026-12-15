# Evidence and scope of the paired replays

| Question | Evidence | Inference |
|---|---|---|
| Is a four-probe arrival effect detectable? | Paired fixed IVF mean observed minus shuffled recall on the one-pass panels is -0.000085 on NYC and +0.000592 on Chicago. | Small sample contrasts. They do not measure the frequency of production drift. |
| Does repeated demand establish a saving during insertions? | Repeated TLC, 0.99, partial/fixed C ratios 0.948, 0.995 and 1.002. The constructed shift has much larger consistent savings. | Stable demand is imposed. TLC repeats 512 trips 256 times per checkpoint. These 131,072 query rows require 1,024 batch calls. |
| Does the panel warm up? | Median first/subsequent pass ratio 0.99963 at 0.99 over 60 TLC checkpoints, range 0.91851 to 1.75199. | The first pass follows validation and the 0.95 workload. This diagnostic does not identify a cache effect. |
| Is strict calibration reliable? | Repeated TLC and Gowalla, 3/24 held-out passes. One-pass NYC and Chicago in completion order, 7/24 plain and 24/24 with the margin. Shuffled, 9/24 and 23/24. | The two experiments use different samples, volumes and tasks. Only the within-v4 rule contrast uses the same panels. A pass requires the mean at every checkpoint, not every individual query. |
| Does maintenance pay with fresh trips? | Under the margin, rebuilt/fixed cost ratios in Chicago are 0.748, 1.077, 0.871. Charging calibration gives 0.710, 1.039, 0.834. NYC ratios all exceed one. Under 0.99 no qualifying alternative beats fixed on observed order. | Two favorable Chicago pairs, no stable cross-city advantage. The losing seed is retained. Chicago also has two favorable shuffled pairs. |
| How does the workload change? | The New York taxi fixture spans two months and 12 dimensions. Chicago spans four nonconsecutive months and 16 dimensions. Both include 1M records. The fresh test contrasts a 100k NYC subset with Chicago 1M. | No causal city, dimensionality, or size effect. Only the TLC matrix tests expiration and radius queries. No trace records actual ANN requests, ingestion lag, or maintenance decisions. |
| Does spatial execution matter? | R-tree and maintained zone bitmaps, equality of masks and timed updates. | Costs depend on coarse public zones and implementation. |
| Do native results transfer? | Scheduled IVF, native Quake, plus CrackIVF adaptation on a frozen index with a repeated panel. | The frozen control's 18.5% saving cannot establish payback during continued insertions. |

## Inspect the evidence

The fresh replay logs record every measured budget. Each ledger charges only its selected search and the calibration prefix it would need. The margin rule selects twice the plain 0.999 probe count up to 128. When alternative rules select the same count, they share a measurement. The four-probe result belongs to the cost ledger only if selected. All costs in machine-readable files are in milliseconds, and distance counts exclude centroid selection. The per-seed rows in fresh-v4-ledgers.json support the cumulative figure. Results use serial wall time and can vary with the host.

## Review checklist

- Contribution. Can a reviewer see which decision the benchmark changes? Yes. The plain Chicago comparison has no qualifying fixed-index seed at 0.999. The margin makes all three pairs interpretable.
- Clarity. Can readers follow the evidence from question to conclusion? The demand controls, strict-rule table, paired cost curves and limitations use the same definition of attainment.
- Experimental strength. Are both favorable and adverse outcomes retained? The losing Chicago seed, shuffled failure and lower-target outcomes are reported.
- Completeness. Does this establish production demand? No. Completion times constrain eligibility only. A real request trace and independent deployments remain untested.
- Design. Is the margin selected on the test panel? No. The common doubling rule was fixed before the v4 measurements. An exact tree supplies the top ten and exhaustive float64 distances independently check them.
