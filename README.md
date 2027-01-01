# Carpool
## Shared scans for sparse attention over tiered KV caches

[Paper PDF](PAPER.pdf) · [Manuscript](PAPER.md) · [RTX 5080 checkpoint](CHECKPOINT.md) · [Mac results](results/mac-full) · [Abstract](abstract.md) · [Original proposal](PROPOSAL.md)

## RTX 5080 measurements

On a 7B NF4 checkpoint with 16,384 tokens and eight questions, a pinned union fetch took 1.339 ms against 2.466 ms for private sparse copies. A passive cache took 1.344 ms. With one question the union was 7.4% slower than a private fetch. The 7B position test improved F1 by 6.13 points by closing gaps on the same selected blocks.

[Transfer and generation measurements](results/pinned-7b-rtx5080/report.txt) · [Matched RTX 5080 and Mac replay](results/rtx5080/comparison.csv) · [3B answer quality](results/squad-3b-rtx5080/comparison.txt)

## M4 Max reference results

### Can the decoder use the blocks it retrieves?

On 192 questions, moving the question 14,336 positions away from fixed cached blocks cost 37.13 F1 points on Qwen2.5-0.5B and 5.13 on 3B. Moving the evidence and question together still hurt the smaller model. Shifting the whole prompt preserved all relative distances and changed mean F1 by less than 0.1 point on either model.

![The same cached tensors with different position gaps](results/gap-3b-mac/gap.svg)

[Follow-up protocol](POSITION_PROTOCOL.md) · [Length sweep](results/lengths-mac/summary.csv) · [Cross-model effects](results/positions-3b-mac/comparison.txt) · [Matched placement replay](results/placement-mac/summary.csv)

### When does saving reads matter?

At 16,384 tokens the exact union saved 19.4% over reading the whole file and 5.0% over separate sparse reads. These timings used the original positions. The strongest comparison changes with context length.

In the original short-context run on the M4 Max, the exact union cut file-backed retrieval time by 33% versus reading the article densely. Once we included ranking, retrieval and sixteen decoding positions, the means were 207.59 versus 208.07 ms. The paired interval includes no difference. The stronger result concerns where the quality loss comes from. On the 3B model, independent top-four selection lost 4.21 F1 points against dense attention. Sharing under a twelve-block limit lost another 2.37.

[Service timings](results/serve-mac/summary.csv) · [Retrieval repeat](results/storage-repeat/summary.csv) · [3B comparison](results/squad-3b-mac/comparison.txt) · [QASPER retrieval](results/qasper.csv)

### How much should questions share?

On 384 grouped SQuAD questions with the 0.5B model, admitting twelve shared blocks while letting each question choose four reduced distinct block demand by 27.0% versus independent top-four selection. The estimated F1 change was −1.00 point (paired 95% interval −3.22 to +1.17). Forcing one common list cost 25.80 points. These are generated answers with resident KV tensors. See [the paper](PAPER.md) for the allocation rule and limits.

![SQuAD quality and distinct block demand](results/squad-mac/frontier.svg)

### What does gathering cost?

On the M4 Max, the cheapest way to fetch KV blocks depended on payload size
and concurrency. Independent gathering was fastest for the native 8 KiB
blocks at every tested stream count. Deduplication reduced logical requests
but introduced work to find unique IDs and expand the gathered data.

### What if the next selection is unknown?

We used the preceding full-attention step's eight highest-mass blocks for
each stream as a predictor. We also froze each stream's first list and
compared both to a current-step oracle. We scored positions 1–7, starting
the cache empty. Each group has eight persistent slots. Counts sum over
three layers, two KV heads, and seven steps with 32 distinct questions.

| Selector | Context mass captured | Shared LRU misses | Coordinated misses |
|---|---:|---:|---:|
| Current oracle | 81.80% | 2,136 | 395 |
| Previous step | 80.27% | 1,823 | 353 |
| Frozen per stream | 79.61% | 453 | 83 |

The frozen lists save traffic at a modest average loss of attention mass.
At 32 slots, the previous-step comparison narrows to 358 versus 221
misses. These are simulations over full-attention trajectories. Sparse
execution could change subsequent tokens and rankings. The paper separately
evaluates a single common list and measures retrieval using synthetic KV tensors.

[Predictor sweep](results/mac-full/predict.csv) · [Full trace replay](results/mac-full/replay.csv) · [Fetch times](results/mac-full/summary.txt) · [Policy choices](results/mac-full/dispatch.csv)
