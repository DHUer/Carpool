# Carpool · When should concurrent decode streams share a KV scan?

## Abstract

Concurrent decoders can select overlapping regions of a common context. How much of that overlap translates into faster retrieval? We trace full attention under 32 concurrent questions over a synthetic ledger and replay sparse block requests. With eight persistent slots per KV group, coordinating requests within each step reduces logical misses from 2,207 to 404 relative to a shared LRU. Yet on an M4 Max, grouping the requests is slower than independent gathering at the model's native block size for all six concurrency levels. Larger synthetic blocks shift the advantage toward dense transfers. These results motivate choosing a fetch policy by both request count and block size. They leave end-to-end decoding performance and accuracy open.

## 1. Sharing opportunities

For each layer and KV head, let Sᵢ be stream i's set of blocks and R the blocks resident before a step. Independent gathering requests Σᵢ |Sᵢ| blocks. A shared scan needs only |(∪ᵢ Sᵢ) ∖ R| new blocks if it serves resident hits first and distributes each miss to all consumers. We compare with a shared LRU servicing streams sequentially. Both simulations retain the same final LRU order. This isolates within-step duplication and eviction from replacement policy.

We sample eight positions from Qwen2.5-0.5B-Instruct with a 2,048-token ledger, using either the same question or 32 different questions. At layers 3, 11 and 21 we sum full attention over 32-token blocks and average over the seven query heads associated with each KV head. Selecting the eight highest-mass blocks per stream requires full attention, so these are oracle requests. We report the fraction of shared-context mass retained, conditional on attention falling inside the ledger.

For distinct questions, mean pairwise Jaccard similarity is 0.817 and remains 0.798 after removing block zero. Across the six layer-head pairs and eight positions, 12,288 requests reduce to 713 within-step distinct blocks before persistent caching. At 64 slots, passive and coordinated retrieval both incur 199 misses. Sharing adds most value when the working set can evict useful blocks within a step.

## 2. Can one common list suffice?

We evaluate positions 1–7 separately. The static selector averages position-zero block weights across streams once per layer and KV head. The pooled oracle recomputes this average at each position. The individual oracle ranks each stream separately. Each stream receives eight blocks. We count the sum of union sizes across steps and groups before caching.

| Distinct questions | Mean mass retained | Minimum retained | Blocks |
|---|---:|---:|---:|
| Static common list | 79.50% | 39.26% | 336 |
| Pooled oracle | 80.57% | 37.71% | 336 |
| Individual oracle | 81.80% | 41.33% | 660 |

The static list gives up 2.30 percentage points on average relative to individual selection. The low minima caution against inferring answer quality from the mean. A larger study should test a common list augmented by per-stream exceptions.

## 3. Fetch cost and policy choice

We replay distinct-question indices from layer 11, KV head zero. Independent gathering indexes a CPU tensor before copying the result. Union gathering deduplicates indices on CPU and expands the transferred blocks on device. Dense transfer copies all 64 blocks before indexing on device. All paths return identical tensors. We time eight steps per repetition in randomized policy order with synchronization at the boundaries.

| KiB per block at 32 streams | Independent µs | Union µs | Dense µs |
|---:|---:|---:|---:|
| 8 | 166 | 277 | 240 |
| 64 | 802 | 535 | 466 |
| 256 | 12,285 | 1,627 | 1,035 |

These are medians over 11 repetitions. Only 8 KiB corresponds to the traced head. The larger payloads preserve the indices while increasing synthetic tensor size.

In a post hoc analysis, we choose the lowest median policy per payload and stream count on repetitions 0–4. On repetitions 5–10 the choice matches the fastest median in all 18 cells. The union wins only at 64 KiB and 16 streams. Summing one test median per cell gives 6.94 ms for the table versus 8.01 ms for dense, the best fixed policy. This estimates a 13.4% reduction under equal weighting. It excludes calibration and dispatch overhead and reuses the same trace. It tests timing stability only.

## 4. Scope

Unified memory cannot establish PCIe or NVMe savings. The next experiment should replay identical block IDs on the RTX 5080 and recalibrate the table. A serving evaluation must then include online selection, attention computation, physical traffic counters and task accuracy on diverse long contexts. See the [checkpoint](CHECKPOINT.md) and [raw measurements](results/mac-full).
