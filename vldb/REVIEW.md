# PVLDB Vol. 20 submission: build and simulated review

Build: `tectonic main.tex` (or `pdflatex main && bibtex main && pdflatex main && pdflatex main`). Before submitting, compile once with pdflatex in Overleaf, the official toolchain. Category: [Experiment, Analysis & Benchmark]. Limit: 12 pages excluding references. Current length: about 8.5 pages of body, which leaves room for the experiments below.

## Editorial decision (simulated, round 1): Major Revision

The panel had five seats: Journal-Fit, Methodology, Domain (KV offloading), DB Systems/Storage and Devil's Advocate. All ran on the same model family, each with a fresh context and no view of the other reports. No seat recommended Accept.

Consensus strengths:
- Fixed-selection replays with bit-identical or same-string checks.
- Frozen-tensor position controls.
- Strongest-baseline framing.
- Honest null results.
- About 450 numbers audited against PAPER.md with no copied-value mismatches.

### Fixed in this revision (text only)
- **Corrected statements that contradicted the intervals:**
  - "vanished within serving time" now reads about 5% on the M4 Max and parity on CUDA.
  - The Amdahl sentence said "three times faster"; it now says "one third faster".
  - "As good as round robin" now reads "cannot establish an advantage".
  - "Coalescing adds nothing" now reads "could not detect a benefit".
  - "Cost little quality" now says the 3B cost is significant.
- **Dropped hedges and labels restored:**
  - the topics were reused from earlier short-context work, so this is not a blind test
  - the 7B run is exploratory
  - the gap controls and dispatch analysis are post hoc
  - union counts are logical costs
  - fresh prefill can change answers
  - the persistence payoff is not established
- **Passive-cache comparison scoped.** It now says that passive and union serve the same capped selection with no eviction, so it isolates coalescing, not coordinated admission. The abstract says "pinned host-to-device", not "host payload".
- **Gap closing credited to its precedents:** Block-Attention re-encoding, LongHeads, Prompt Cache, TurboRAG, StreamingLLM and InfLLM. It is presented as a controlled measurement. The certified gap is now called trivial at 1.0000.
- **Citation descriptions corrected:** ShadowKV, MagicPIG, H2O/SnapKV, Lost in the Middle, "longest common prefix". DB framing corrected: a contrast with cooperative scans, greedy view selection and access-path selection, all verified.
- **New text on timing and regime:** per-experiment timing boundaries, and a threats paragraph on the modest regime, the distractor design, the unbounded passive cache and the absence of equivalence tests.

### Needs new experiments (not done; listed as threats to validity)
1. A passive cache under uncapped independent selection, and a bounded LRU below the 41.85 MiB union, so coordination is actually tested.
2. A regime where offloading binds: GPU memory limited or contexts of 64K and up, per-step and per-head selection (Quest-style), more streams, direct I/O on NVMe with device counters.
3. Same-domain distractors with evidence in the middle or back, and a non-lexical selector, to test "not retrieval" without building it in.
4. More checkpoints across families and sizes, plus a 7B dense control at 16K.
5. A per-question breakdown at cap 12: gainers and losers against independent selection, worst-decile loss.
6. Either an experiment linking the two themes (per-consumer rotation of shared keys at attention time against private copies), or repositioning the paper as a fixed-selection attribution study with two case studies.
7. Optional: an exact ILP admission optimum, a fitted affine read model, TOST equivalence margins.

### Open author decisions
- Confirm EA&B rather than Regular Research.
- Decide whether to keep "Carpool" in the title; the Journal-Fit seat suggested dropping it.
- Confirm the inferred affiliations of S. Dai and S. Du.
- Add acknowledgments and any disclosure of AI assistance (TODO in main.tex).
