# Follow-up design

The existing replays and Figure 4 are frozen. These checks are exploratory. They use the original quality gate and the same one-step margin above the first 0.999 validation pass. No tuning on held-out responses.

1. Rebuild and retime the two Chicago 1M policies three more times for each original completion-order seed. Reuse its five panels, validation grid and randomized test order. Alternate policy order. Test whether the first favorable prefix and the sign at 1,024 requests change. Repetitions measure execution variability on shared queries.
2. On NYC 1M use the three matched completion-order panels and the 3 km zone R-tree with maintained bitmaps. Verify exact eligible truth against active coordinates. Run fixed and rebuilt IVF once per seed, serving each query individually with its own selector. Time selector updates and preparation, index operations, calibration up to the first pass, and test searches. Exclude initial build. Compare policies within this spatial task. Test all eight 128-request prefixes in all five rounds, including failures. This changes the predicate, the truth and the query execution mode relative to the global batched replay.

For both checks a pair qualifies only when validation passes and both held-out means reach the target at every update. Compute C and C+V separately, and report non-crossings through the largest tested volume. Run CPU timings serially after preparing the truth. Preserve raw measurements and code with per-file digests.
