# Carpool
## Shared scans for sparse attention over tiered KV caches

[Experimental paper](PAPER.md) · [RTX 5080 checkpoint](CHECKPOINT.md) · [Mac results](results/mac-full) · [Original proposal](abstract.md)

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
