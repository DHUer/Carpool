# Shared KV Retrieval Across Queries and the Cost of Distant Evidence

PVLDB Vol. 20 submission, Experiment, Analysis & Benchmark category.

Xinyu Qiu, Ruiyang Xu, Chuhong Xu, Shimeng Dai, Jack Liu, Bo Su, Shaoshuai Du

**[Paper (PDF)](vldb/main.pdf)** · [LaTeX source](vldb/main.tex) · [Simulated review and revision roadmap](vldb/REVIEW.md) · [Replication guide](CHECKPOINT.md) · [Position protocol](POSITION_PROTOCOL.md) · [Measurements](results)

## Abstract

When several questions about one long document are served from an offloaded key–value (KV) cache, each question retrieves a sparse set of KV blocks. The questions can share a read even when each attends to different text. We separate three decisions that determine what a decoder receives: admission of distinct blocks across queries, assignment of admitted blocks to each decoder, and access, the physical plan that fetches them. We also separate a fourth, the positions at which the decoder uses retrieved states. In a 16,384-token experiment on an RTX 5080 with a quantized 7B model, sharing reduced the mean pinned host-to-device payload from 112 to 41.85 MiB and cut retrieval time by 45.7% relative to private sparse copies. An ideal batch-local cache serving the same capped selection transferred the same bytes: coalescing its misses reduced copies by 38% with a time ratio of 0.996 (95% interval 0.991–1.001), and with one stream the union path was 7.4% slower than private retrieval. On grouped SQuAD questions, a shared admission cap of twelve blocks reduced logical distinct block demand by 27.0% with an estimated 0.5B F1 change of -1.00 point (-3.22 to +1.17); on 3B the cap cost a further 2.37 points (0.55 to 4.26). Holding selected blocks fixed and closing gaps in their rotary positions raised answer F1 by 36.33 points for a 0.5B model in a preregistered comparison on an M4 Max (36.00 when reproduced on CUDA), by 1.15 and 0.86 at 3B (intervals spanning zero), and by 6.13 for the 7B checkpoint in an exploratory run. Evaluations of retrieval plans should therefore measure answer quality and positions separately from traffic.

## Build the paper

```bash
cd vldb
tectonic main.tex    # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The template files (`acmart.cls`, `pvldb.sty`, `ACM-Reference-Format.bst`) are the official [PVLDB Vol. 20 template](https://github.com/vldbproceedings/VLDB-Template). Figures in `vldb/figures` are PDF conversions of the SVG charts under `results/`.

## Reproduce the measurements

Run `python -m unittest discover` and `python reproduce.py` from the repository root to recompute the reports from the recorded outputs without inference. [CHECKPOINT.md](CHECKPOINT.md) gives the full commands, hardware records and model hashes for both the Apple M4 Max and RTX 5080 runs.
