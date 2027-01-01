# Carpool · When should concurrent decode streams share a KV scan?

## Abstract

Concurrent decoders can select overlapping regions of a common context. How much of that overlap translates into faster retrieval? We trace full attention under 32 concurrent questions over a synthetic ledger and replay sparse block requests. With eight persistent slots per KV group, coordinating requests within each step reduces logical misses from 2,207 to 404 relative to a shared LRU. Yet on an M4 Max, grouping the requests is slower than independent gathering at the model's native block size for all six concurrency levels. Larger synthetic blocks shift the advantage toward dense transfers. We then separate the number of blocks admitted across streams from the number each decoder consumes. On 384 grouped SQuAD questions, discounting redundant relevance improves answer F1 by 3.31 points over pooled relevance at an eight-block limit. A twelve-block limit reduces distinct requests by 27.0% relative to independent selection with an estimated 1.00-point F1 loss. End-to-end offloaded throughput remains open.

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

## 5. Allocating a shared retrieval budget

The ledger experiment assumes the system already knows which blocks each stream wants. We now ask a different question. Given a hard limit on the union of selected blocks, which blocks should the system admit? Ranking blocks by total popularity can spend several slots on a question whose local list is already full.

Let each question i score block b with nonnegative weight wᵢᵦ. Normalize each row by the sum of its four largest weights, leaving zero rows at zero. For a set S of admitted blocks, define fᵢ(S) as the sum of its four highest normalized scores for i, using zero for missing entries. Our objective F(S) is the mean of fᵢ(S) across questions. We choose at most C blocks. Each question then reads its own four highest scoring admitted blocks. Thus C controls distinct fetches, while four controls each stream's attention work. They need not move together.

**Marginal value.** Let tᵢ be the fourth largest admitted weight for question i, initially zero. Admitting a new block adds max(0, wᵢᵦ − tᵢ) to that question's utility, using normalized weights. The threshold can only rise as the set grows. Therefore F is monotone and submodular. Greedy selection repeatedly picks the highest mean marginal value. For C = 4, the first four picks coincide with summed normalized relevance up to ties. For C > 4, the threshold discounts redundant coverage.

For any intermediate set S, the optimum is at most F(S) plus the sum of the C largest remaining marginal gains. This follows by adding the optimal set to S and bounding each new gain by its value at S. We take the minimum of these upper bounds and the unconstrained utility. Also, the next greedy step closes at least 1/C of the residual gap. Iterating C times recovers the classical 1 − (1 − 1/C)^C bound of [Nemhauser, Wolsey and Fisher](https://doi.org/10.1007/BF01588971). This guarantee concerns the lexical objective alone. A high-scoring block can still omit the answer.

### Experimental design

We group [SQuAD v1.1](https://arxiv.org/abs/1606.05250) development questions by Wikipedia article. For each article we concatenate the first eight paragraphs, selecting the first question from each. This stresses competition between different evidence locations. It differs from the original benchmark, which provides the relevant paragraph. We split the context into nonoverlapping 64-token blocks and pad its final block with newlines. The system and user header is always retained.

Our online selector uses BM25-style weights over lowercased word tokens, with k₁ = 1.2, b = 0.75 and article-local document frequencies. Each distinct query term contributes once. No answer text or model attention enters the ranking. We compare the common list, caps of eight and twelve, independent top-four lists, uniformly sampled four-block lists and the complete context. The random baseline uses one draw per question. The pooled control in the allocation audit ranks by summed normalized scores and then gives each question its best four available blocks.

All policies share a dense prefill of the article. We gather selected keys and values in original order at every layer, preserve the original rotary positions, and process each question afresh against those tensors. We take 16 greedy decoding steps and truncate at the first end token. We score normalized exact match and token F1 against the best matching annotation. Evidence coverage requires every block intersecting the first annotated span. Later KV states can encode earlier passages, and the same answer may appear elsewhere. Consequently, missing the annotated span does not make a correct answer impossible.

We report paired percentile intervals from 10,000 resamples of entire articles with replacement, seed 42. These intervals describe variation across the observed articles under an exchangeability assumption. They omit sampling variation across models, prompt templates and choices of question. Multiple exploratory contrasts receive no multiplicity correction. The dense prefix is already resident during gathering. Union counts are logical costs for a potential offloaded implementation.

[RetroInfer](https://arxiv.org/abs/2505.02922) couples a vector index to GPU–CPU buffer management. Our selector instead isolates how one shared admission limit couples the questions. A direct throughput comparison requires a common storage backend, a matching accuracy constraint and longer contexts.

### Results on 384 questions

![Tradeoff between shared article blocks and answer F1](results/squad-mac/frontier.svg)

| Selection | Mean distinct blocks | Evidence covered (%) | Exact match (%) | F1 (%) |
|---|---:|---:|---:|---:|
| Dense | 21.19 | 100.0 | 49.22 | 62.59 |
| Random four per question | 17.06 | 16.4 | 21.61 | 29.18 |
| Common four | 4.00 | 34.9 | 31.77 | 40.03 |
| Pooled, cap 8 | 7.96 | 60.9 | 45.57 | 55.65 |
| Greedy, cap 8 | 8.00 | 67.7 | 49.48 | 58.97 |
| Pooled, cap 12 | 11.83 | 75.0 | 53.13 | 62.17 |
| Greedy, cap 12 | 11.92 | 79.2 | 55.47 | 64.83 |
| Independent top four | 16.33 | 83.1 | 56.51 | 65.83 |

**What does the fourth-best threshold buy?** At cap eight, mean normalized utility rises from 0.8564 to 0.8754 relative to pooled scoring. Evidence coverage rises by 6.77 percentage points and answer F1 by 3.31 points (paired 95% interval 0.67 to 6.09). At cap twelve the F1 difference is 2.65 points (0.61 to 4.72). The two methods have equal admission limits. Their actual distinct counts differ slightly because an admitted block can go unused. At cap twelve the greedy utility reaches 0.9713 against an upper bound of 1.0000. This leaves at most 0.0287 mean lexical utility for a better solver, with no corresponding bound on answer quality.

**How much sharing is too much?** Relative to independent selection, a cap of twelve uses 27.0% fewer distinct blocks with an estimated F1 change of −1.00 point (−3.22 to +1.17). Equivalence is unproven. At eight blocks, the reduction reaches 51.0% and F1 falls by 6.86 points (−10.83 to −2.79). The common four lose 25.80 points. Across the same questions, the cap-twelve selector obtains 76.16 F1 when the first annotated evidence is covered and 21.76 otherwise. This association also reflects differences in question difficulty.

The dense control scores below independent retrieval by 3.24 points, with a paired interval for independent minus dense of −0.60 to +7.34. The observations are consistent with both a small loss and a retrieval benefit. Article lengths range from 9 to 31 blocks. These short contexts, one small model and one question selection per paragraph limit extrapolation. The allocation experiment was exploratory, including the addition of the pooled comparison after initial results.

## 6. Implications

A shared fetch interface should expose two budgets. One limits how many distinct blocks cross the memory boundary. The other limits the number each decoder consumes. Collapsing the two budgets forces every question to read the same list. At the opposite extreme, independent selection discards opportunities to share near-substitutes. A practical optimizer should price the union and measure answer quality separately. Even a smaller union may be slower when deduplication dominates, as the fetch experiment illustrates.

The next test is a discrete GPU with identical selected IDs and measured host traffic. Only after measuring selector cost, data movement, attention and decoding together can we claim a serving speedup. The [checkpoint](CHECKPOINT.md) includes the [article records](results/squad-mac), [paired analysis](results/squad-mac/summary.csv) and [matched control](results/squad-mac/pooled.txt).
