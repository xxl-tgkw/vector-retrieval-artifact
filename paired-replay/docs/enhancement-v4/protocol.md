# Follow-up design fixed before v4 measurements

The primary audit checks whether cheaper refresh survives held-out quality, fresh demand and different trip data. Keep v3 intact. Recompute seed-paired wins against fixed only if both policies pass the validation and held-out mean at all five checkpoints. Compare the first pass with subsequent passes of v3 within a checkpoint. Earlier validation and other targets may warm the index. This diagnostic cannot identify the causal effect of caching.

Use the nested NYC TLC 100k and a new 1M trip sample from the City of Chicago's Divvy data for January, April, July and October 2024. The months sample four seasons, with gaps. Use one half as base, five equal append batches, refresh at rounds two and four. Compare fixed, partial, warm and rebuilt global IVF under completion order and a common-base suffix permutation for seeds 0, 1, 2. Use 256 validation and 1,024 test trips per update sampled without replacement across all five checkpoints within each replay. A trip must have ended by the observed watermark and share no source identity with the indexed records. Query roles are identical for both orders. The same requests are paired across methods and alternative budgets. These are imposed requests, not ANN logs.

Select the first passing probe count on the doubling grid from 1 to 128, for .99 and .999. Add a predeclared safety margin of one doubling step (capped at 128) above the .999 selection. Retain infeasibility at the endpoint. Stop validation at the first .999 pass or the endpoint. Each alternative pays the validation prefix it needs, the margin costs no extra calibration. Log every measured validation batch and the union of selected test budgets plus the four-probe diagnostic, in randomized test-budget order. A shared selection is measured once. Each policy has its own initial build and history. No test-driven rescue. Aggregate C and C+V, worst checkpoint, distance counts and number of successful seeds. The main comparison is observed order. The shuffled arm is an order control. No pooling of distinct cities or execution modes for cost comparisons.

Writing outline
1. Define an auditable decision under a held-out quality constraint.
2. Retain the paired protocol, spatial controls and native comparisons.
3. Distinguish repeated-demand, stress and fresh-demand evidence.
4. Report attainment, paired wins, calibration cost and limits, then place references on a separate page.
