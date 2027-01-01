# Paper 2: PVLDB (VLDB 2027, Research track) title and abstract

Historical proposal (December 2026). See [the experimental draft](README.md) for measured results and narrower claims. The proposed evaluation below remains future work.

Recommended angle: A ("many streams, one context"), with B (persistent, indexed KV) used only as the storage substrate. B on its own is already covered by RetroInfer (PVLDB), Octopus (ATC'26) and AlayaDB (SIGMOD'25 Companion); see the related-work section below.

## Title

Recommended:
Carpool: Shared Scans for Sparse Attention over Tiered KV Caches with Many Concurrent Decode Streams

Alternatives:
1. Many Streams, One Context: Multi-Query Optimization for Retrieval-Based Attention over GPU, DRAM, and SSD
2. Fetch Once, Attend Many: Cooperative KV Retrieval for Concurrent Long-Context Decoding on Commodity Hardware

System name check: no LLM or KV-cache system called "Carpool" was found. The only exact hit was CARPool, a 2020 cosmology method (arXiv 2009.08970), which is unrelated.

## Suggested PVLDB subject area

Database systems for ML/AI: storage, buffer management and shared query processing for LLM inference. Secondary area: database engines.

## ABSTRACT (to submit today)

Long-context inference often runs many decode streams over one shared context: multi-user codebase QA, parallel agents, best-of-n sampling, tree search. When its key-value (KV) cache outgrows GPU memory, it is offloaded to DRAM and SSD, and sparse attention fetches only the entries each step needs. Existing offloading systems plan retrieval per request: each stream probes its own index, issues its own PCIe and NVMe transfers, and caches its own results, so I/O grows with the stream count. Prefix caching and shared-prefix kernels leave these data-dependent fetches uncoordinated. Our insight is that attention over a shared context is a concurrent query workload: queries across streams, steps, and layers tend to touch overlapping, skewed sets of KV clusters. Carpool stores the context once, indexed and cluster-contiguous on SSD and DRAM, and adds three techniques: shared cluster scans that fetch each selected cluster once per step for all streams; a concurrency-aware optimizer that picks, per head, the GPU-resident set, a shared index probe, or a shared dense scan; and a GPU buffer pool shared across streams and sessions, whose replacement and prefetching exploit cross-stream reuse and query correlation. We evaluate on one consumer-GPU workstation with open-weight models of three to eight billion parameters and million-token contexts, using RULER, LongBench v2, InfiniteBench, and SCBench, against open-source sparse-attention and offloading systems, measuring decode throughput and latency, PCIe and NVMe traffic, and accuracy versus full attention.

## Full-paper result sentence (fill in after experiments)

On a single RTX 5080 workstation, with [X] concurrent streams over a [X]-token shared context, Carpool raises aggregate decode throughput by [X]x and cuts PCIe/NVMe bytes per generated token by [X]x compared with the strongest baseline ([BASELINE]). Its accuracy stays within [X] points of full attention on RULER, LongBench v2, InfiniteBench and SCBench. With a single stream, it is within [X]% of [BASELINE]. Reusing the persisted index across sessions cuts time-to-first-token by [X]x compared with re-prefill.

## Contributions, each with the experiment that must back it

1. Workload characterization. We treat decode-time attention over a shared context as a concurrent query workload and measure four properties: cross-stream overlap of the selected KV clusters, access skew (sinks and heavy hitters), correlation across steps and layers, and the gap between attention-mass recall and exact top-k.
   Experiment: collect full-attention traces at 128K or less on SCBench shared-context tasks, best-of-n and parallel-agent runs. Report per-head Jaccard overlap of the selected clusters against the number of streams, and attention-mass recall against the budget. This is the go/no-go experiment.
2. Shared cluster scans. Each step and layer, the union of all streams' probes is fetched once, and a cluster-major batched attention kernel applies each cluster to every stream that selected it.
   Experiment: measure bytes moved and aggregate throughput as the number of streams grows from 1 to 32. Compare against two ablations on the same index: per-stream retrieval, and per-stream retrieval with a shared passive cache (AVSG/UnifiedKV-style deduplication).
3. Concurrency-aware access-path optimizer. For each head, it chooses among the resident set, a shared probe and a shared dense scan, using a cost model over the size of the union and the bandwidth of each tier (the classic crossover between index scan and full scan, here driven by concurrency).
   Experiment: show where the crossover falls as the number of streams and the context length vary. Compare against fixed policies, and compare the cost model's predicted step time with the measured one.
4. A buffer pool shared across streams and sessions, over a persistent cluster-contiguous store on DRAM and NVMe. Replacement is aware of how many streams share each cluster, and prefetching targets the union of the predicted next-step clusters.
   Experiment: GPU-budget sweep comparing hit rate and bytes against per-stream LRU (the RetroInfer wave-buffer default); 1M-token runs that spill to NVMe; cross-session reuse compared with re-prefill.

## Closest related work verified in this session (links checked, abstract or snippet read)

- RetroInfer. PVLDB (VLDB 2026). https://arxiv.org/abs/2505.02922, doi 10.14778/3796195.3796212. Code: https://github.com/microsoft/RetrievalAttention.
  What it does: a wave index (cluster centroids held in GPU memory, KV stored in contiguous CPU blocks) plus a wave buffer that caches in GPU memory with LRU. Single request, GPU and CPU tiers.
  How we differ: many streams over one context, fetches shared across streams, an NVMe tier, and a buffer pool shared across streams. This is the main reviewer comparison and the main baseline.
- AlayaDB. SIGMOD 2025 Companion (industry track). https://arxiv.org/abs/2504.10326, doi 10.1145/3722212.3724428.
  What it does: treats attention as query processing inside a vector database. A rule-based optimizer picks the query type (Top-k, Filter or DIPR) and the index type for each inference task. It also offers context reuse through attribute filtering, index sharing across GQA heads, and SPDK-based disk storage.
  How we differ: AlayaDB picks a plan per query. We do multi-query, shared execution, and our access path depends on concurrency. Do not claim the "attention as query processing" framing as new.
- Octopus. SIGOPS ATC 2026. https://arxiv.org/abs/2603.17803.
  What it does: SSD-based sparse KV retrieval. It clusters co-activated entries offline, places clusters across multiple SSDs, and balances load at retrieval time.
  How we differ: its abstract describes no sharing of fetches across concurrent streams. Do not claim cluster-contiguous SSD layout as new.
- StrideKV (arXiv 2612.35527, Dec 2026) and AVSG (arXiv 2609.37538, Sep 2026). https://arxiv.org/abs/2612.35527, https://arxiv.org/abs/2609.37538. Snippets only.
  What they do: reuse retrieved KV across decode steps within one request. AVSG sort-merges requested entries against the HBM buffer and fetches only the misses.
  How we differ: they reuse within one stream; we share across streams. Cross-step reuse is a baseline component, not one of our claims.
- UnifiedKV (arXiv 2612.15197) and MonoKV (arXiv 2612.31925). Snippets only.
  What they do: pool KV pages across requests for serving native sparse-attention models in disaggregated clusters, and retain hot pages.
  How we differ: page pooling in the datacenter versus coordinated per-step shared fetches on a single node.
- Shared-prefix dense attention: Bifurcated Attention (https://arxiv.org/abs/2403.08845) and Parallel Prompting (https://arxiv.org/abs/2611.15130). Snippets only.
  What they do: load the shared document KV once for many streams, but only for dense attention over KV that already sits on the GPU.
  How we differ: our selections are sparse, data-dependent and offloaded.
- Async Attention (arXiv 2612.13771). Snippet only.
  What it does: batches adjacent tokens so they share KV reads, and runs CPU retrieval over offloaded KV.
  Check before submission: confirm whether the sharing is within one stream only.
- LMCache (https://arxiv.org/abs/2510.09665): stores KV and shares it across engines and queries at the level of whole requests, not per decode step.
- Not re-verified in this session (cite from memory, check before the full paper): RetrievalAttention, PQCache (SIGMOD'25), InfiniGen (OSDI'24), ShadowKV, MagicPIG, Squeezed Attention, IMPRESS (FAST'25), CachedAttention (ATC'24), DuoAttention (retrieval and streaming heads), ECHO (OSDI'26), PulseInfer, HiSparse, MFlashKV, Spin.
- Properties already published, which must not be claimed as findings: query/key out-of-distribution behavior (RetrievalAttention); cross-layer speculative prefetch (InfiniGen); retrieval versus streaming heads (DuoAttention); cross-step reuse (StrideKV, AVSG, FreeKV); cluster index with GPU buffer (RetroInfer).

## Top novelty risks and minimal experiment plan

Risks:
- RetroInfer is a PVLDB paper on the same substrate. Reviewers may read Carpool as "RetroInfer plus batching". The gain over per-stream RetroInfer with a shared cache must be large and explained.
- A passive shared cache (AVSG, UnifiedKV, MonoKV) may capture most of the deduplication without coordination. The ablation in contribution 2 has to beat it.
- The overlap hypothesis may fail for diverse questions over the same document. Overlap is likely high for best-of-n and tree search but lower for multi-user QA. If so, narrow the scope to parallel sampling and agents.
- The 2026 arXiv field is moving fast. A cross-stream preprint could appear before review, so cite everything above.

Plan (at most 5 bullets):
- Week 1 (go/no-go): run Llama-3.1-8B with INT4 weights under full attention at 128K or less. Trace the top clusters per head across streams. Measure overlap, skew, correlation across steps and layers, and recall against budget.
- Build on the open code in microsoft/RetrievalAttention, so RetroInfer's index and buffer are inherited and serve as the baseline. Add union fetch and a cluster-major kernel, then sweep the number of streams.
- Add an NVMe tier that reads cluster files with io_uring into pinned host buffers (GPUDirect Storage is unlikely on a consumer GPU). Run 1M-token contexts with Llama-3-8B-1048k or Qwen2.5-7B-Instruct-1M; at 128 KiB/token, Llama's KV is about 128 GiB, so it must spill past 128 GB of DRAM. Measure cross-session reuse against re-prefill.
- Ablations: optimizer against fixed paths; sharing-aware replacement against LRU; prefetch on and off.
- Baselines: RetroInfer/RetrievalAttention, ShadowKV, MagicPIG, InfiniGen, PQCache, Quest. First check that each builds on Blackwell (sm_120) with a recent CUDA, and report any that do not. The Mac Studio is optional and appears only in an appendix (unified memory, no PCIe); leave it out of the abstract.
