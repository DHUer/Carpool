# Carpool · Shared KV retrieval and the cost of distant evidence

## Abstract

Eight questions about one document may share a read even when each attends to different text. We separate the number of blocks admitted across queries, the blocks consumed by each decoder and the positions at which the decoder uses them. In a 16,384-token experiment on an RTX 5080 with a quantized 7B model, sharing reduced the mean host payload from 112 to 41.85 MiB and cut retrieval time by 45.7% relative to private sparse copies. A passive cache captured nearly all the saving. Coalescing its misses reduced the number of copies by 38%, with a time ratio of 0.996 and a paired 95% interval of 0.991–1.001. With one stream the union path was 7.4% slower than private retrieval. On 192 questions we then held selected blocks fixed and closed gaps in their rotary positions. Answer F1 rose by 36.00 points for 0.5B on CUDA and 36.33 on an M4 Max. At 3B the gains were 0.86 and 1.15, with both intervals spanning zero. The quantized 7B checkpoint gained 6.13 points on CUDA. These results delimit the benefits of coordinated reads and show why measuring traffic alone cannot establish a better retrieval plan.

## 1. How much should streams share?

Consider eight questions about a paper. If every question consumes four blocks, separate retrieval issues 32 block requests. Forcing every question to share the same four blocks minimizes the union, but a question about the methods may need evidence that the other seven never request. A third option is to admit twelve blocks across the group and let each question choose four from those twelve. This limits offload traffic without increasing the number of tokens each stream attends to.

Three physical decisions determine which states a stream receives. **Admission** determines which distinct blocks the group may use. **Assignment** determines which admitted blocks each question reads. **Access** decides whether to gather exactly the requested blocks, bridge gaps or scan the file. Admission and assignment can change answers. Access must preserve the assigned tensors. A fourth decision, the positions assigned to the retrieved states, can change answers even when the state selection stays fixed. We test it separately so that gains from a position transformation are never credited to an I/O strategy.

We begin with a synthetic ledger to isolate overlap in full-attention traces and the cost of gathering one head. We then evaluate grouped questions from SQuAD and QASPER, measure real multi-layer file reads and time serving through sixteen positions. Finally, we extend contexts with controlled distractors and test whether the decoder still uses the retrieved evidence. Sections 1–9 describe the Apple M4 Max with 64 GB of unified memory, using eager attention, MPS and FP16. Sections 10 onward use a discrete GPU and revisit both the quality and cost of sharing.

### Replay model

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

## 4. From an oracle trace to an online decision

An oracle trace tells us which blocks to fetch only after computing full attention. We therefore ask how much a previous query position predicts the next. At positions 1–7 the previous position's eight highest-mass blocks per stream retain 80.27% of shared-context mass on distinct questions, compared with 81.80% for the current oracle. Freezing the first eight-block list for each stream retains 79.61%. The [predictor replay](results/mac-full/predict.csv) uses trajectories generated with full attention. Sparse decoding could change both subsequent tokens and rankings. To avoid assuming that a full-attention trajectory remains available online, the next experiment ranks article blocks from the question text before decoding and then generates new answers.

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

[RetroInfer](https://arxiv.org/abs/2505.02922) couples a vector index to GPU–CPU buffer management. Our selector instead isolates how one shared admission limit couples the questions. A direct throughput comparison requires a common storage backend, a matching accuracy constraint and longer contexts. [PagedAttention](https://arxiv.org/abs/2309.06180) supports sharing KV pages across requests. The admission problem here begins after the shared context exists, when different questions nominate different subsets of its pages.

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

## 6. Does the optimizer protect the right blocks?

### A rank-based counterexample

A cheaper alternative simply cycles through questions, admitting their first-ranked blocks, then their second-ranked blocks, and so on. It skips duplicates until reaching the cap. The original question order breaks ties. Each question then keeps its four best admitted blocks. When C is at least the number of distinct first choices, round robin guarantees every question its top hit. Maximizing total lexical value has no such guarantee.

At cap eight, round robin scores **60.10 F1** against greedy's 58.97. The paired difference for greedy minus round robin is −1.13 points (95% interval −4.14 to +1.89). At twelve, the scores are 64.34 and 64.83 respectively, a difference of +0.49 (−1.27 to +2.33). We cannot establish an advantage over this simple baseline.

The [rank decomposition](results/squad-mac/rank.csv) suggests why. Greedy retains an average of 2.54 blocks from each independent top four at cap eight. Round robin retains fewer, 2.23, yet always keeps the first choice. Greedy drops that first choice for 55 of 384 questions. Those 55 contribute 5.33 of the 6.86 lost F1 points versus independent retrieval. This is an accounting identity. Those questions may also be harder or lose more lower-ranked evidence. It motivates testing a first-choice constraint without claiming that forcing a particular block recovers the loss.

### A second domain

We repeat retrieval on the [QASPER](https://arxiv.org/abs/2105.03011) v0.3 development split. We concatenate all full-text paragraphs in order. We require at least 768 tokens and four questions whose first eligible answer annotation cites only paragraphs that each match exactly once. We take the first four such questions. This excludes ambiguous matches, figure-only questions and papers with too few supported questions. Of 281 papers, 81 qualify, yielding 324 questions. Lengths range from 1,743 to 20,112 tokens with median 4,558. We score each question by the fraction of annotated paragraph tokens retrieved, then average equally across questions. We do not generate answers on this dataset.

| Admission rule | Recall at cap 8 (%) | Recall at cap 12 (%) |
|---|---:|---:|
| Pooled | 14.40 | 16.60 |
| Greedy | 16.23 | 18.75 |
| Round robin | 16.93 | 18.56 |
| Independent, unrestricted | 19.34 | 19.34 |

Paired bootstrap intervals resample whole papers. At cap eight, greedy gains 1.83 recall points over pooled (0.15 to 3.59) and differs from round robin by −0.70 (−2.70 to +1.36). At cap twelve, the corresponding differences are +2.15 (+0.40 to +3.94) and +0.19 (−0.79 to +1.12). Even independent lists recover all cited tokens on just 2.47% of questions. The local limit of 256 tokens and lexical ranker are serious constraints here. Relaxing shared admission alone cannot resolve them.

### Do retained states carry the missing context?

[CacheBlend](https://arxiv.org/abs/2405.16444) studies how to combine cached chunks that lacked the appropriate preceding context. Here the situation is reversed. A retained key or value can encode information from omitted predecessors. We recompute the exact same retained SQuAD token IDs twice. The first control keeps gaps in rotary positions, including the original question offset. The second packs the tokens contiguously and moves the question with them. The header, decoder, selected IDs and order remain fixed.

| Selection | Full prefill then gather | Recompute with gaps | Recompute compactly |
|---|---:|---:|---:|
| Independent | 65.83 | 65.09 | 65.65 |
| Greedy, cap 12 | 64.83 | 63.18 | 63.27 |
| Common | 40.03 | 41.47 | 39.03 |

Entries are answer F1 times 100. At cap twelve the cached minus gapped difference is +1.65 points (−1.62 to +4.81). Even among 80 questions missing some annotated evidence, the point difference is only +1.23 (−6.01 to +8.96). The [paired controls](results/squad-mac/context.csv) leave the sign uncertain. They do not establish equivalence or rule out context leakage.

### The quality price depends on the model

We repeat the grouped QA comparison using Qwen2.5-3B-Instruct. The [cross-model audit](results/squad-3b-mac/comparison.txt) checks question identifiers, annotated evidence and selected blocks one by one. Both models receive identical block choices. The measured quantity is answer F1 times 100.

| Selection | 0.5B | 3B |
|---|---:|---:|
| Dense attention | 62.59 | 78.89 |
| Independent top four | 65.83 | 74.68 |
| Greedy, cap 12 | 64.83 | 72.31 |
| Round robin, cap 12 | 64.34 | 72.14 |
| Pooled, cap 12 | 62.17 | 69.51 |
| Greedy, cap 8 | 58.97 | 65.42 |
| Round robin, cap 8 | 60.10 | 67.55 |
| Pooled, cap 8 | 55.65 | 60.21 |
| Common four | 40.03 | 42.67 |

For the larger model, moving from dense attention to independent top four costs 4.21 points. Capping the resulting union at twelve using greedy admission costs a further 2.37 points (95% interval for the loss 0.55 to 4.26). The total difference from dense attention is 6.58 points. This decomposition separates the price of local sparsity from the additional price of sharing. A comparison with dense attention alone hides that distinction.

The 3B results also reproduce the concentration of loss. Under cap eight the same 55 questions missing their first choice contribute 7.21 of the 9.25 lost points. Greedy minus round robin is −2.13 points at eight (−5.63 to +1.40) and +0.17 at twelve (−1.38 to +1.71). The guarantee for greedy controls its own lexical objective. It gives no reason to prefer it over rank-based allocation on this answer metric.

The independent-minus-dense difference shifts by −7.45 points across model sizes (paired interval −12.35 to −2.82). We use the same article resample for both models. In contrast, the change in the cap-twelve penalty relative to independent selection is −1.36 points (−3.65 to +1.00) on the signed F1 scale. Thus the evidence of a model interaction is stronger for local sparsity than for cross-stream admission. The two checkpoints belong to one model family. We cannot attribute the difference solely to parameter count.

## 7. What happens when KV actually comes from a file?

We persist real Qwen2.5-0.5B-Instruct article tensors in block-major order. Each 64-token block holds 24 layers, keys and values, two KV heads and 64 FP16 components per head, or 768 KiB. A short common header remains outside the file. We time plan construction, synchronous file reads, transfer to MPS and rearrangement into contiguous per-layer tensors for eight questions. Each output must equal the direct in-memory gather bit for bit. We exclude prefill, file creation, question ranking and model execution. The input IDs come from the same SQuAD selections as the quality experiment.

We compare contiguous runs per question, the exact union of runs across questions, a union that also bridges single missing blocks, and one dense read. For the simple cost model of a fixed cost per read plus a linear cost per byte, joining two runs saves one fixed cost and adds the cost of the gap. Each gap decision is independent. Bridging is optimal exactly when its extra byte cost is at most the saved fixed cost, with either choice optimal on ties. We check this rule against exhaustive partitions of small request sets. Real read times need not be linear.

| Cap 12, eight questions | MiB requested | Reads | Mean ms | Time relative to dense |
|---|---:|---:|---:|---:|
| Per question | 24.00 | 25.35 | 3.888 | 1.387 |
| Exact union | 8.94 | 5.81 | 1.844 | 0.658 |
| Bridge one block | 11.06 | 2.98 | 2.135 | 0.762 |
| Dense | 15.89 | 1.00 | 2.802 | 1.000 |

Each entry averages 48 articles. We shuffle the twelve access and selection combinations, warm each once and take each article's median over three repetitions. The exact union beats the dense read on all 48 articles at cap twelve. Its ratio of summed medians is 0.658 (paired article bootstrap interval 0.634–0.685). The corresponding ratios are 0.828 for independent lists and 0.527 for cap eight. Bridging one gap saves calls but increases elapsed time. This result differs from the small synthetic one-head benchmark because both the storage path and the bytes grouped under one index have changed.

These are successful application reads on macOS using F_NOCACHE on an immediately written temporary file. The flag does not establish physical media traffic. A model download ran concurrently. We report this first pass separately from any quiet-machine replication. No physical PCIe or NVMe counters were collected. The [storage report](results/storage-mac/summary.csv) measures only retrieval. A gain of roughly one millisecond here can be negligible once decoding is included.

### Which savings survive decoding?

After the model download finished, we repeated the file benchmark. Exact union at cap twelve took 1.94 ms versus 2.89 ms for dense, winning on 46 of 48 articles. The [replication](results/storage-repeat/summary.csv) gives a time ratio of 0.670 (0.633 to 0.710).

We also examine the serving cost after an index and article file already exist. We score blocks from their decoded text, assign four per stream under cap twelve, fetch the selected KV, attach the resident header, tokenize the questions and generate 16 greedy positions for all eight questions. We measure time to the first generated ID and through the sixteenth, synchronizing at both boundaries. We exclude article preprocessing, file construction, answer detokenization and scoring. One randomized pass per article follows a warmup on the first article. Each path must reproduce the recorded exact match and F1 for every question. A fourth path runs fresh prefill on the selected text in compact positions. It needs no article KV file and can generate different answers.

| Access path | First token (ms) | Sixteen positions (ms) | F1 (%) |
|---|---:|---:|---:|
| Per-question reads | 43.87 | 215.06 | 64.83 |
| Dense file read, then select | 38.15 | 208.07 | 64.83 |
| Exact union | 37.16 | 207.59 | 64.83 |
| Fresh compact prefill | 194.60 | 365.68 | 63.27 |

A dense **file read** still gathers four blocks per question before decoding. Dense **attention** in the earlier quality table instead uses every block. Conflating these baselines would attribute a change in attention work to the storage plan.

Relative to per-question reads, the union reduces mean first-token time by 15.3% and total time by 3.5%. Against the stronger dense-read path, the paired ratios are 0.974 (0.942 to 1.010) and 0.998 (0.982 to 1.013). A one-third retrieval improvement yields no clear total-time improvement in this regime. In the separate retrieval run dense access accounts for only about 1.4% of the measured serving time. Amdahl's law therefore predicts a whole-query gain below 0.5% if only that component becomes one third faster. This estimate combines component times from two experiments.

Fresh compact prefill changes both timing and the states used for prediction. The apparent advantage of stored KV depends on amortizing article prefill and file creation. These measurements do not establish when a first visit pays for persistence. See the [service measurements](results/serve-mac/summary.csv).

## 8. A longer article changes the strongest baseline

How should we extrapolate from the short-context experiment? Suppose each of n streams reads k blocks of b bytes, the file holds L blocks and the union has size U. Ignoring gaps, the three byte counts are Lb for a dense read, nkb for private sparse reads and Ub for the exact union. The byte saving relative to the cheaper alternative is therefore b × (min(L, nk) − U). Once L reaches nk, further growth cannot increase that saving at fixed U. A comparison only against dense reads can continue to improve indefinitely. The argument concerns bytes. Seeks, contention, gathering and decoding determine wall time.

We test this distinction by starting at L = nk = 32 blocks and extending the context to 128 and 256 blocks. We sample 24 of the 48 SQuAD topics without replacement (seed 426). Each retains its eight questions and original evidence. We append disjoint sets of QASPER development papers as distractors, giving each group nested contexts of 2,048, 8,192 and 16,384 tokens. Each longer input starts with the exact shorter input. The article comes first, so the question moves farther from its evidence. This is a controlled distance test. It does not model uniformly scattered answers.

We prefill the longest sequence in causal chunks of 512 tokens, persist its real 0.5B KV tensors, then expose just the prefix required at each length. We recompute lexical scores over the visible blocks and assign four blocks per question under cap twelve. Each topic receives all twelve combinations of length and path in shuffled order, once each, after a single union warmup on the first topic. For a given length, dense, private and union paths must generate identical answer strings. A fourth path admits each stream's top four without a shared cap and fetches the resulting union. Intervals resample the 24 topics as paired units, 10,000 draws. Context construction is outside the timed request.

![First-token time, evidence coverage and answer quality as distractors grow](results/lengths-mac/lengths.svg)

| Context | Dense read, ms | Private, ms | Exact union, ms | Uncapped union, ms | Capped F1 (%) |
|---|---:|---:|---:|---:|---:|
| 2,048 | 206.65 | 212.05 | 204.60 | 207.63 | 61.77 |
| 8,192 | 223.59 | 218.09 | 208.38 | 208.34 | 46.79 |
| 16,384 | 256.01 | 216.99 | 206.23 | 213.77 | 22.19 |

The table gives time through sixteen positions. At 16,384 tokens the union saves 19.4% against dense (time ratio 0.806, interval 0.787–0.822), but only 5.0% against private sparse reads (0.950, 0.908–0.988). Dense traffic reaches 192 MiB, private traffic remains 24 MiB and the union requests 8.97 MiB. Its ratio to the uncapped union is 0.965 (0.917–1.007). At this length we have evidence for deduplicating requests but little evidence for a further latency benefit from constraining admission. The [length sweep](results/lengths-mac/summary.csv) records the three comparisons separately.

**A discrepancy in quality.** Capped evidence coverage falls only from 77.60% to 76.04%, yet F1 falls 39.58 points (paired interval for the change −45.23 to −33.71). Removing the shared cap does not rescue the result. Uncapped F1 falls from 63.80 to 23.35. Coverage alone cannot distinguish a ranker that dropped critical surrounding words from a decoder that cannot use the retained evidence at its original distance.

## 9. A controlled test of distance after retrieval

The answer-bearing blocks in the preceding test often remained near the beginning of the context. Their physical copies were contiguous after retrieval, yet the attention calculation still placed the question thousands of positions away. Could the decoder lose access to information that had already been fetched?

### Experimental separation

We froze a [follow-up protocol](POSITION_PROTOCOL.md) after observing the length sweep and before running long-context inference on the other 24 SQuAD topics. These topics had been used in earlier short-context work. The follow-up uses 192 questions and distractors from disjoint sets of QASPER training papers. We specified one primary comparison on the 0.5B model. We then repeated all seven conditions on 3B as an exploratory replication, verifying the same question IDs, block assignments, annotated evidence and distractor sources across models.

First, choose blocks within the first 2,048 tokens. Because attention is causal, these states cannot see the later distractors. Keep these tensors fixed and move the starting position of the question from the end of the short context to the end of the 16,384-token context. All question and answer positions move together. This isolates distance without changing rank, evidence, stored keys or values.

Next, select four blocks per question using the entire 16,384-token context under cap twelve. We compare the original positions, removing the trailing gap alone, closing all gaps, and freshly prefilling the selected text contiguously. Removing only the trailing gap starts each question immediately after its own last retained block. Closing all gaps also moves the keys into consecutive positions after the header. Fresh prefill recomputes the states without discarded predecessors. A dense control exposes all context tokens to the question.

### Changing coordinates without recomputing the prefix

In the default rotary position embedding used here, write R(p) for the per-frequency rotation at position p. The stored key is R(p)k. Moving it to position q requires one additional rotation, R(q − p)R(p)k = R(q)k. We compute the rotations in FP32, cast back to FP16, leave values unchanged and preserve token order. The transformation changes explicit relative positions. It cannot undo the influence of earlier attention layers on k or the values. It therefore need not reproduce fresh prefill. We test the rotation against direct application of the model library's implementation.

Position reassignment has precedent. [StreamingLLM](https://arxiv.org/abs/2309.17453) uses cache-relative positions for retained tokens in streaming inference. [InfLLM](https://arxiv.org/abs/2402.04617) retrieves distant information using a limited active window. Our question is how much quality changes when the same sparse selection is served at different coordinates, and whether this effect transfers between two model sizes.

### Results

| Positions and visible information | 0.5B F1 (%) | 3B F1 (%) |
|---|---:|---:|
| Short selection, short offset | 59.53 | 72.57 |
| Same tensors, long offset | 22.40 | 67.44 |
| Long selection, original positions | 22.63 | 67.42 |
| Long selection, remove trailing gap | 53.21 | 69.61 |
| Long selection, close all gaps | 58.96 | 68.57 |
| Long selection, fresh compact prefill | 61.59 | 69.72 |
| Full dense attention at 16,384 | 21.04 | 69.23 |

![Paired changes in answer F1 with matched topics and selected blocks](results/positions-3b-mac/positions.svg)

**Primary result.** Closing all gaps while preserving the long selection improves the smaller model by 36.33 F1 points (paired 95% interval 30.87 to 41.77). All 24 topic means improve. We use 10,000 whole-topic resamples with seed 973 as specified. Moving only the question in the short-selection control costs 37.13 points (−42.77 to −31.52). Reranking at the long offset changes F1 by just +0.23 points (−1.76 to +2.05) relative to the shifted short selection. These interventions identify a failure that can arise even when retrieval is unchanged.

Most of the gain is available by moving the question alone. Removing the trailing gap adds 30.58 points (23.72 to 37.25). The extra 5.75 points from also rotating keys have an interval of −0.14 to +11.70. Fresh compact prefill is 2.64 points above rotated reuse, with an interval spanning zero. None of these comparisons establishes equivalence.

**Model dependence.** The 3B change from closing all gaps is +1.15 points (−4.80 to +6.88). The difference in effects, 3B minus 0.5B, is −35.18 points (−42.83 to −27.88) under paired resampling of the same topics. Moving only the question costs the larger model 5.13 points. Dense attention on the smaller model also performs poorly. The data implicate long-distance use of front-loaded evidence in these checkpoints. They do not identify parameter count as its cause, nor do they imply a universal advantage for changing positions.

### Is distance from the evidence sufficient to explain the effect?

We returned to the smaller model and moved each entire padded SQuAD article from the front to the back of its 16,384-token context. The distractors moved to the front in their original order. We translated the selected block IDs under that permutation, checked that their token contents matched exactly, and processed them in their new document order. We recomputed full prefill for each layout because causal predecessors changed. This is a different intervention from moving the question alone.

| Serving condition | Front F1 (%) | Back F1 (%) | Front ms | Back ms |
|---|---:|---:|---:|---:|
| Original positions, union | 22.63 | 26.62 | 206.64 | 195.08 |
| Remove trailing gap, union | 53.21 | 24.33 | 204.39 | 197.47 |
| Close all gaps, union | 58.96 | 58.21 | 203.57 | 200.54 |
| Close all gaps, private | 58.96 | 58.21 | 208.06 | 205.54 |
| Close all gaps, dense read | 58.96 | 58.21 | 247.44 | 239.71 |
| Fresh compact prefill | 61.59 | 61.80 | 357.26 | 352.75 |

We replay the fixed selections from real files. Times start after ranking and include reads, any position changes and sixteen decoding steps. We shuffle layout and method order and run each once per topic after warmup. The three access paths that close all gaps return identical generated strings within each layout. At the front, union time divided by private time is 0.978 (0.932 to 1.029). At the back it is 0.976 (0.935 to 1.016). The reduction against dense reads persists, while these intervals admit no gain against private sparse reads. We see no large latency penalty for compact positions in this experiment. We have not isolated the rotation kernel's cost.

Moving the article close to the question does little by itself. At the back, closing all gaps improves F1 by 31.59 points (25.17 to 37.49), whereas removing just the trailing gap fails to help. For 136 questions every selected block belongs to the SQuAD article, so moving it preserves the order as well as the content of the visible blocks. The improvement on this subset is 29.87 points (21.76 to 37.26). Recomputed states still have different causal predecessors. The next diagnostic removes that ambiguity.

### Move the gap without changing the content

We freeze the cached states from the 2,048-token selection and vary only rotary coordinates. Let H denote the prompt header, E the retained evidence and Q the question with its generated continuation. A shift adds 14,336 to every coordinate in a specified group. This experiment leaves the small gaps within E unchanged. The first two conditions reproduce the short and shifted scores above. The other two are post hoc controls.

![Four coordinate assignments on the same frozen tensors](results/gap-3b-mac/gap.svg)

Shifting E and Q together preserves their mutual distances but separates both from H. **Even with evidence just as close to the question, the smaller model loses 28.13 points** (−33.01 to −23.19). The 3B change is −1.05 (−3.73 to +1.62). The result rules out a pure question-to-evidence distance explanation for the smaller checkpoint. It does not distinguish the influence of particular system instructions from that of special tokens in the header.

As a numerical control we translate H, E and Q together. In exact arithmetic the common rotation cancels from each query-key inner product. Mean F1 changes by −0.08 and −0.04 points on the two models. Three decoded strings on 0.5B and two on 3B change, consistent with a small numerical perturbation under mixed precision. These [controls](results/gap-mac/summary.csv) test relative geometry without adding a single distractor token. The before-gap and common-shift intervals use paired topic resampling, seed 936.

## 10. Which conclusions survive a discrete GPU?

We repeated the experiment on a GeForce RTX 5080 with 16 GB of device memory and a Threadripper PRO 7975WX with 128 GB of host memory. The workstation ran native Windows 11 with an attached display, NVIDIA driver 595.95, PyTorch 2.11.0+cu128, Python 3.12 and NumPy 2.5.2. The M4 Max used PyTorch 2.16.0, Python 3.14 and NumPy 2.6.0. Both used Transformers 4.57.3. We verified the three weight files against the original SHA-256 digests and kept eager FP16 inference for the replication. The observations compare two complete software and hardware configurations. They cannot isolate the effect of the accelerator.

### A policy calibrated on one machine can lose on another

Both native runs produced the same 512 sampled token IDs across the two ledger conditions. The attention measurements still differ slightly. For distinct questions the average block Jaccard was 0.819 on CUDA and 0.817 on MPS. Individual oracle recall over positions 1–7 was 81.79% and 81.80%, respectively. The previous-step rule retained 80.26% on CUDA. For all timing comparisons below we replayed the **Mac block IDs** on both machines, including the single-stream cases. Only the separate native experiment recomputed the block IDs on CUDA.

![Calibrated policy and held-out fetch time on the same Mac trace](results/rtx5080/device.svg)

With 32 streams and 64 KiB payloads, the median across all eleven CUDA trials was 189 µs for union and 277 µs for dense. The Mac favored dense at 466 µs over union at 535 µs. At 256 KiB both favored dense. Even for the 8 KiB native block, increasing concurrency from one to 32 changed the CUDA winner from private gathering to a full copy. Small transfers expose the host work required to construct a gather.

On the original five/six split, nine of 18 [dispatch decisions](results/rtx5080/fixed/dispatch.csv) changed. The CUDA choices matched the lowest held-out median in all 18 cells. The sum of test medians was 6.704 ms, compared with 7.511 ms for dense, the strongest fixed method, and 7.617 ms for the Mac choices applied to CUDA. This is a 10.7% reduction relative to the fixed method under equal cell weights. The trace and machine are reused across calibration and evaluation. Timing noise, the synthetic scaling of payloads and eight steps per trial all limit the precision of the crossover points.

### Quality replication with identical block choices

The [device audit](results/rtx5080/devices.txt) checks each question, annotation block and selected ID in all six original policies before comparing answer quality. The independent tokenizer-only QASPER replay also reproduced all 648 recorded rows. The table reports answer F1 on the same 384 SQuAD questions. The last column compares two competitors at the same admission limit.

| Stack and model | Dense | Top four | Greedy 12 | Pooled 12 | Round robin 12 | Greedy minus round robin |
|---|---:|---:|---:|---:|---:|---:|
| MPS 0.5B | 62.59 | 65.83 | 64.83 | 62.17 | 64.34 | +0.49 |
| CUDA 0.5B | 62.41 | 65.30 | 64.98 | 61.60 | 64.25 | +0.73 |
| MPS 3B | 78.89 | 74.68 | 72.31 | 69.51 | 72.14 | +0.17 |
| CUDA 3B | 78.92 | 74.46 | 72.18 | 69.63 | 72.00 | +0.17 |

On CUDA, the change from independent retrieval to cap twelve is −0.32 points for 0.5B (paired 95% interval −2.54 to +1.89) and −2.28 for 3B (−4.23 to −0.39). The [3B comparison](results/squad-3b-rtx5080/round.txt) gives a greedy advantage of only 0.17 points over round robin (−1.38 to +1.71), versus 2.54 over pooled scoring (+0.47 to +4.58). At cap eight the point estimate favors round robin by 2.03 points. The two devices therefore support the same qualification. Optimizing marginal lexical value helps relative to a sum of scores, while preserving the highest-ranked individual blocks remains competitive.

### Bytes saved, first token and full request

The Windows file path uses buffered reads with an explicit seek on a single descriptor. The Mac path requests F_NOCACHE. We compare methods on each platform separately. We cannot infer a difference in SSD bandwidth from these numbers. On the 48 short articles, [retrieval alone](results/storage-rtx5080/summary.csv) at cap twelve took 7.40 ms for union, 9.57 for bridging single gaps, 13.89 for dense and 16.00 for private. The ratio to dense was 0.533 (0.503–0.566), compared with 0.670 in the second Mac pass. In [full serving](results/serve-rtx5080/summary.csv), the CUDA ratio to dense was 0.894 for the first token and 0.994 for sixteen positions (0.985–1.008). The full-request interval again includes equal performance.

| CUDA, eight streams | Union first ms | Private first ms | Union total ms | Private total ms | Dense total ms |
|---|---:|---:|---:|---:|---:|
| Short articles | 54.03 | 63.35 | 609.58 | 619.61 | 613.35 |
| 2,048 tokens | 52.88 | 61.82 | 586.07 | 599.42 | 597.95 |
| 8,192 tokens | 60.05 | 67.44 | 591.81 | 601.32 | 667.06 |
| 16,384 tokens | 68.43 | 76.27 | 610.62 | 615.44 | 739.62 |

The last three rows reproduce the nested sweep on 24 topics. Each fixed-selection access path returned identical answers at each length. At 16,384 tokens, union saves 17.4% through sixteen positions versus a dense read, similar to 19.4% on the Mac. Against **private sparse reads**, the first-token ratio is 0.897 (0.886–0.908), while the full-request ratio is 0.992 (0.980–1.012). The latter is much closer to parity than the Mac estimate of 0.950. Deduplication helps first-token latency, but we cannot establish a full-request improvement over private access at this length on CUDA. Against unrestricted selection the total-time ratio is 1.010 (0.986–1.047).

On the same [length sweep](results/lengths-rtx5080/summary.csv), answer F1 drops 40.01 points from 2,048 to 16,384 tokens, compared with 39.58 on the Mac. The separate position control reproduces this failure with fixed KV states. On 0.5B, moving only the question and continuation costs 37.27 points (31.60–42.94). Shifting both the evidence and question away from the header costs 28.23 (23.25–33.15). Translating the whole prompt changes F1 by +0.03 points. Closing all gaps on the long selection improves F1 by 36.00 points (30.64–41.38), with all 24 topics improving.

On 3B, the [corresponding improvement](results/positions-3b-rtx5080/summary.csv) is 0.86 points (−4.73 to +6.19), close to the Mac estimate of 1.15. The paired difference between model effects on CUDA is −35.14 points (−42.53 to −28.17). Moving only the question costs 4.87 points. Moving the evidence with it costs 1.18. Translating the entire prompt changed three decoded strings and reduced mean F1 by 0.69 points, versus a reduction of just 0.04 points in the Mac control. Exact cancellation in the rotary algebra does not guarantee invariant greedy decoding under FP16.

In the [placement replay](results/placement-rtx5080/summary.csv), closing all gaps on the 0.5B model improves F1 by 32.85 points even after relocating the article to the back (26.54–38.70). With compact positions held fixed, union/private total time is 0.979 for front placement (0.964–0.992) and 0.972 for back placement (0.939–0.995). Unlike the nested sweep, these timings start after ranking. Together the experiments show much smaller savings over private sparse access than over a full read, with the sign of the former sensitive to the workload and timing protocol.

## 11. What does coordination add to a passive cache?

The file benchmark combines three costs. The system must read blocks, transfer their contents and rearrange the resulting tensors. To isolate the last two costs, we use page-locked host memory and a preallocated device buffer. We include the strongest alternative suggested by the ledger replay, a passive cache that has room for every distinct block in the current batch.

### A larger checkpoint and an identical selection

We repeat the 24-topic position workload on a [quantized Qwen2.5-7B-Instruct checkpoint](https://huggingface.co/unsloth/Qwen2.5-7B-Instruct-bnb-4bit/tree/bdd404162d94997f390efbfa660eb3f21cbbc81d). We use NF4 weights with BF16 computation, PyTorch scaled dot-product attention and 1,024-token prefill chunks. The resulting BF16 cache has 28 layers, two tensors per layer, four KV heads and 128 dimensions per head. Each 64-token block occupies 3.5 MiB. The 16,384-token file equivalent is 896 MiB, excluding the resident header. For every topic we check the questions, distractor sources, annotated evidence and 32 selected block IDs against the original Mac experiment. For the single-stream control we retain only the first question and its four assigned blocks.

The five methods use the same decoder-ready output layout. **Resident** indexes a hot copy of the entire context already on the GPU. **Private** issues contiguous copies within each stream. **Passive** uses first-touch order, fetching each missing block individually and keeping it until all streams have been served. **Union** sorts distinct IDs and coalesces adjacent misses across streams. **Dense** copies the full context in one call. We precompute each transfer plan and device indices for all five methods. This gives the passive control a precomputed mapping and omits the CPU cost of sorting for union. For both shared methods the cache starts empty and there are no evictions. This models an ideal batch-local cache. It does not reproduce any particular serving engine.

We time synchronized copies from pinned host memory, on-device indexing where needed and final layout conversion. Every timed output must equal the resident gather bit for bit. We warm each method, shuffle five passes per topic and report means of topic medians. Copy counts and MiB are for the completed tensor payloads. They exclude link overhead and internal device traffic.

| Access | One stream MiB | One stream ms | Eight streams MiB | Eight streams copies | Eight streams ms |
|---|---:|---:|---:|---:|---:|
| Resident | 0 | 0.098 | 0 | 0 | 0.530 |
| Private | 14 | 0.363 | 112 | 26.54 | 2.466 |
| Passive | 14 | 0.387 | 41.85 | 11.96 | 1.344 |
| Union | 14 | 0.390 | 41.85 | 7.42 | 1.339 |
| Dense | 896 | 16.735 | 896 | 1 | 17.156 |

The one-stream control exposes the cost of expansion when there is nothing to deduplicate. Union takes 7.4% longer than private retrieval. At eight streams it saves 62.6% of the private payload and 45.7% of retrieval time. The union/private time ratio is 0.543 (95% paired interval 0.540–0.545). But the passive control transfers exactly the same bytes as union. Coalescing reduces its copy count by 38%, with a time ratio of 0.996 (0.991–1.001). These intervals use 10,000 topic resamples, seed 887. The [retrieval results](results/pinned-7b-rtx5080/report.txt) support eliminating duplicate transfers. They leave the incremental benefit of coalescing uncertain. A resident copy wins wherever it fits in the available budget.

### Do the receive counters follow the payload?

We independently replayed the first topic's exact IDs using synthetic pinned blocks of identical size. We sampled whole-device NVML PCIe byte counters around each synchronized request for 21 randomly ordered passes, including idle, resident and known-size copy controls. We difference unsigned 32-bit counters modulo 2³². Every observation spans less than 18 ms, too short for a full 4 GiB increment on one PCIe 5.0 ×16 direction. The counts include unrelated board traffic. We report the medians as returned by the driver.

| Eight streams, one topic | Tensor MiB | Received MiB | Transmitted MiB |
|---|---:|---:|---:|
| Resident | 0 | 0.006 | 0.002 |
| Private | 112 | 122.527 | 12.263 |
| Passive | 38.5 | 42.127 | 4.219 |
| Union | 38.5 | 42.120 | 4.215 |
| Dense | 896 | 980.033 | 98.000 |

On this topic, union and passive each fetch eleven blocks. The receive count falls 65.6% versus private, matching the reduction in payload on this particular selection. With a single question, private and union each deliver 14 MiB and the medians are 15.320 and 15.323 MiB. Pure 14, 112 and 896 MiB uploads yield 15.314, 122.502 and 980.027 MiB received, about 9.4% above payload. The [paired counters](results/pinned-7b-rtx5080/counts.txt) establish that relative traffic follows the copy plan on this replay. They do not identify the source of the excess.

We excluded a different instrument from the traffic estimates. Polling the [instantaneous throughput API](results/pinned-7b-rtx5080/link.txt) after synchronization missed activity, while concurrent polling during a sustained upload indicated about 90 GiB/s, above the link's one-way limit. We retain these diagnostic samples to distinguish the invalid rate estimate from the independently read cumulative counters.

### The same evidence under three position assignments

After the retrieval benchmark, we run all eight questions through sixteen generation positions once per topic and condition, in shuffled order. We include the union transfer for both cached conditions. Fresh execution takes the selected text directly and recomputes its states. All conditions exclude block ranking, initial construction of the long prefix and the choice of a transfer plan. The measured interval ends after answer detokenization. NVML reports whole-board energy during that interval, including unrelated display activity and excluding host power.

| 7B condition | Answer F1 | Exact match | Mean ms | Mean joules |
|---|---:|---:|---:|---:|
| Original positions | 69.86 | 56.25 | 818.7 | 139.1 |
| Close all gaps | 75.99 | 64.06 | 824.2 | 139.3 |
| Fresh compact prefill | 75.10 | 63.02 | 1,195.6 | 255.4 |

Closing all gaps improves F1 by 6.13 points (1.98 to 10.28) relative to the original positions. Relative to fresh compact prefill, the difference is +0.89 points (−2.90 to +4.77). These are exploratory comparisons on the same 192 questions. The 7B experiment changes size, quantization, precision and attention implementation together. The effect across the three checkpoints does not follow a simple ordering by parameter count. The observed private-to-union saving of 1.13 ms is also small beside more than 800 ms of serving time. The isolated retrieval experiment cannot establish a whole-request speedup against a passive cache.

## 12. Implications

A shared fetch interface should expose two budgets. One limits how many distinct blocks cross the memory boundary. The other limits the number each decoder consumes. Collapsing the two budgets forces every question to read the same list. At the opposite extreme, independent selection discards opportunities to share near-substitutes. A practical optimizer should price the union and measure answer quality separately. Even a smaller union may be slower when deduplication dominates, as the fetch experiment illustrates.

A deployment can start with three diagnostics. First compare with the cheaper of a shared dense read and private sparse reads. Next hold selected IDs fixed and check that changing the access plan preserves outputs. Finally, move a gap across those same states before blaming the ranker for degraded answers. A serving system can share storage up to the point where per-stream position changes diverge. If the same physical key needs different rotations for two consumers, the implementation must preserve the original or perform the adjustment during attention. Our implementation uses private gathered tensors.

Evidence in these long inputs occupies one article amid unrelated research text. We have not tested diffuse multi-hop evidence, learned per-layer routing, independently arriving sessions or sustained multi-tenant contention. Nor have we compared with a full RetroInfer installation, measured physical NVMe traffic or tested million-token inference. The [replication guide](CHECKPOINT.md) links the raw traces, hardware records and paired reports.

## References

Chaojun Xiao et al. (2024). [InfLLM: Training-Free Long-Context Extrapolation for LLMs with an Efficient Context Memory](https://arxiv.org/abs/2402.04617).

Guangxuan Xiao et al. (2023). [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453). [Cache-relative position implementation](https://github.com/mit-han-lab/streaming-llm/blob/main/streaming_llm/pos_shift/modify_llama.py).

Yaoqi Chen et al. (2025). [RetroInfer: A Vector Storage Engine for Scalable Long-Context LLM Inference](https://arxiv.org/abs/2505.02922).

Pradeep Dasigi et al. (2021). [A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers](https://arxiv.org/abs/2105.03011).

Woosuk Kwon et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180).

Pranav Rajpurkar et al. (2016). [SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://arxiv.org/abs/1606.05250).

Jiayi Yao et al. (2024). [CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion](https://arxiv.org/abs/2405.16444).

Qwen Team (2024). [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115).

G. L. Nemhauser, L. A. Wolsey and M. L. Fisher (1978). [An analysis of approximations for maximizing submodular set functions I](https://doi.org/10.1007/BF01588971). Mathematical Programming 14, 265–294.
