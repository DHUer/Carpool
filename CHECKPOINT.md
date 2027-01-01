# Replicating Carpool

## Recorded RTX 5080 runs

The new results use native Windows 11, Python 3.12.4, CUDA 12.8 in PyTorch 2.11.0+cu128, driver 595.95 and NumPy 2.5.2. The RTX 5080 drove a display. Only one inference benchmark ran at a time. Treat the timings as observations on this workstation with a Python executor. See [GPU and host](results/rtx5080/gpu.txt), [package versions](results/rtx5080/packages.txt) and the environment JSON in each directory. The base commit identifies the starting Mac implementation. The updated scripts and the hashes in the measurements specify the replication.

For a clean run, use the commands below with a new output suffix. Keep each model and raw dataset outside Git. The original instructions use Bash syntax. On Windows use Python in UTF-8 mode, set the same environment variables in PowerShell and run each Python command individually. For example, `$env:PYTHONUTF8="1"` and `$env:QASPER="../qasper-train-dev-v0.3.tgz"`. Python writes platform-specific line endings. Check out the tracked source files with LF as specified by .gitattributes.

Install PyTorch first and use `python -m pip install -r requirements-gpu.txt` for the extensions. The FP16 replications use the original runtime. The long-document extensions use Transformers SDPA, Accelerate, NVML and a separate environment with bitsandbytes. Download only the local model files listed in each environment JSON, using the repository name and immutable revision from that file. For the 7B run the [NF4 checkpoint](https://huggingface.co/unsloth/Qwen2.5-7B-Instruct-bnb-4bit/tree/bdd404162d94997f390efbfa660eb3f21cbbc81d) has model.safetensors SHA-256 `99b85155b7bb40344d8c3938c8ec1147b27028804bca5d2e5559cb8e6533747d`. The launcher verifies weights, records tokenizer and configuration hashes and requires one visible NVIDIA board. Use a quiet local machine.

Run `python -m unittest discover` and `python reproduce.py` from the repository root to audit the committed measurements without inference. The latter reads the recorded outputs and recomputes reports in temporary copies. It checks the numeric CSVs with tolerance for small floating-point differences. `python reproduce.py mac` restricts the check to the original experiments. `python reproduce.py --regenerate` writes regenerated reports into the tracked CUDA directories. Run it only when regenerating those results deliberately. The Markdown paper is authored separately. Use `python device_figure.py` and `python render.py` for the new chart and the PDF.

### Additional CUDA controls

[Fixed replay](results/rtx5080/comparison.csv) · [Grouped 3B](results/squad-3b-rtx5080/comparison.txt) · [Pinned transfers and position controls](results/pinned-7b-rtx5080/report.txt)

The initial fixed-ID microbenchmark overlapped checkpoint downloads. On Windows the file-backed benchmarks use buffered seek and read with a single private file descriptor. The original Mac path still uses F_NOCACHE, and Linux uses the advisory DONTNEED hint. These methods offer different caching behavior. The Windows numbers do not measure physical SSD reads. The four archived I/O script hashes in provenance.py refer to the original Mac implementation at 60c1822. The reports accept these exact hashes only for MPS on Darwin. The recorded CUDA runs use the new source hashes.

Use SQUAD and QASPER as below and set Q7 to the 7B local snapshot. Run the following with no other GPU benchmark active. The first command needs the completed CUDA runs described below. The remaining commands are independent of those runs. They use the committed Mac selections as a check and require the 7B environment.

```bash
python device_report.py
out=results/pinned-7b-rtx5080
python pinned.py "$Q7" "$out"
python pinned_report.py "$out"
python link.py "$out"
python link_report.py "$out"
python counters.py "$out"
python counters_report.py "$out"
```

Expect 24 topic files with 50 timed transfers and three generation conditions each. The diagnostic in link.py uses separate sustained loops on synthetic blocks of the same shape with the first topic's selection. It samples NVML in a second thread. Whole-board energy includes unrelated activity. The short windows from the initial synchronous probe in topic-00.json are retained for diagnosis. They occur after synchronization and cannot measure the active copy rate.

The active-window throughput API exceeded the one-way link limit in the upload control. Use the [cumulative PCIe counter measurements](results/pinned-7b-rtx5080/counts.txt) from counters.py. The report checks measured windows and 32-bit wrap handling for 21 passes per case. The first topic has eleven distinct blocks at eight streams.

The reference run lives in [results/mac-full](results/mac-full). Keep it unchanged.
This is an inference checkpoint. No model was trained. The scripts recreate the
synthetic inputs and load Qwen/Qwen2.5-0.5B-Instruct at Hugging Face revision
`7ae557604adf67be50417f59c2c2f167def9a775`. The Mac used a local snapshot.
Its model.safetensors SHA-256 was
`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.
Weights and virtual environments are excluded from Git.

## Replicate the original protocols

The shell examples assume Bash on Linux or WSL2, a recent NVIDIA driver and Python 3.12.
Use a CUDA build of PyTorch supporting Blackwell (sm_120). The following uses
the CUDA 12.8 wheel index. The Mac used PyTorch 2.16.0 and NumPy 2.6.0.
Record any version differences when comparing results. Use the recorded environments above for the tested versions.

```bash
git clone https://github.com/DHUer/Carpool.git
cd Carpool
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(), torch.cuda.get_arch_list()); print(torch.ones(1,device="cuda")+1)'
mkdir -p results/rtx5080
nvidia-smi > results/rtx5080/gpu.txt
python -m pip freeze > results/rtx5080/packages.txt
git rev-parse HEAD > results/rtx5080/commit.txt
bash experiment.sh cuda results/rtx5080
```

For an interrupted run, reactivate the environment and repeat the last command.
The runner checks hardware, software, model revision and hashes of run.py and
runtime.py before resuming. If these change or you modify the analysis scripts,
choose a new output directory. Use one writer per directory. Keep other GPU
work idle. Verify any local snapshot yourself since the revision argument
does not validate local files.

## Completion and comparison

The offline form is `bash experiment.sh mps results/new-mac --local /path/to/snapshot`.
The runner skips complete mode traces and regenerates the analysis and fetch
sweeps. Each NPZ contains mass with shape (8, 3, 32, 14, 64). Expect two NPZ
files and matching JSON prompts and samples, 1,152 rows in replay.csv, eight
controls in controls.json, 360 rows in predict.csv and 198 rows per fetch CSV.
Run `python summary.py results/rtx5080` to check the three timing sweeps.

For a hardware-only comparison, replay the committed Mac IDs on CUDA as well.
This separates sampling differences from fetch performance.

```bash
mkdir -p results/rtx5080/fixed
for scale in 1 8 32; do
    python bench.py results/mac-full --device cuda --scale "$scale" --output "results/rtx5080/fixed/fetch-$scale.csv"
done
python summary.py results/rtx5080/fixed
```

Compare medians by payload and stream count against results/mac-full/summary.txt.
Check sample token IDs and per-mode recall separately for the native CUDA run.
Next measure actual host-to-device bytes and end-to-end decode with a sparse
kernel, then scale context and evaluate QA accuracy. The current benchmark
uses pageable CPU tensors and omits SSD, index construction and attention.

After both timing summaries pass, run the following from the repository root.

```bash
python compare.py results/mac-full results/rtx5080/fixed > results/rtx5080/comparison.csv
```

Expect 54 rows plus a header. A ratio above one means CUDA took less time.
Use only the fixed replay for this comparison. The CSV files alone cannot
verify which trace was used. The native run also writes popularity.csv with
144 rows comparing shared and per-stream selectors on steps 1 through 7.

## Recalibrate the fetch policy

Run `python dispatch.py results/rtx5080/fixed` after the fixed replay. This
writes dispatch.csv in that directory. Compare its 18 choices with
[Mac choices](results/mac-full/dispatch.csv). Report the sum of chosen_us
against the smallest column sum among independent, union and dense.
Repetitions 0–4 choose a path per cell and 5–10 score it. Keep this split
unchanged. This measures repeatability on the same eight positions.

## Grouped SQuAD answer experiment

Use the same environment as above. Run from the repository root. Use a new output directory for any changes to the model, inputs or scripts. The dataset and weights stay outside Git.

```bash
set -euo pipefail
export SQUAD=../squad-dev-v1.1.json
curl -fLsS https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json -o "$SQUAD"
out=results/squad-rtx5080
python qa.py --device cuda --out "$out"
python qa_report.py "$out"
python allocation.py "$out"
```

For the Mac reference substitute mps and results/squad-mac. For offline use add
`--local /path/to/model` to qa.py and supply the same path as the second
positional argument of allocation.py. qa.py validates the dataset hash and
skips complete articles on restart. Preserve the original code because its
hash is checked on resume. Expect 48 article files with 384 unique questions,
summary.csv with six rows and allocation.csv with 144 rows. Compare block
choices before attributing answer differences to inference. Answers are
scored in memory. To inspect generated text, rerun with separate output and
instrument generate() locally. No raw answers or Wikipedia passages are tracked.

The selected KV tensors remain on device. The union size measures how many
distinct article blocks a shared fetch would need. This run provides no
physical transfer counters. Grouping and prompt construction differ from the
standard single-paragraph SQuAD task. Keep the original pilot separate.

For the matched pooled control, run these in the same environment and output directory after qa.py.

```bash
python test_allocation.py
python pooled.py --device cuda --out "$out"
python pooled_report.py "$out" | tee "$out/pooled.txt"
```

Use the same snapshot argument as qa.py if offline. Expect 48 pooled files.
The report checks that questions with identical block sets under both selectors
obtain identical EM and F1. Inspect any mismatch before comparing selectors.

Regenerate the figure with `python frontier.py "$out"` after qa_report.py.

## Selection, context and storage controls

Complete the grouped SQuAD run first. Use the same model, device and SQUAD
environment variable. For the Mac, replace cuda with mps and use the existing
results/squad-mac trace. The inference scripts accept the same --local option.
The original CPU data source for QASPER is a public Allen Institute archive.

```bash
set -euo pipefail
export TRACE=results/squad-rtx5080
python context_control.py --device cuda --out "$TRACE"
python context_report.py "$TRACE"
python round_robin.py --device cuda --out "$TRACE"
python round_report.py "$TRACE" | tee "$TRACE/round.txt"
export QASPER=../qasper-train-dev-v0.3.tgz
curl -fLsS https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz -o "$QASPER"
python qasper.py results/qasper-check.csv
python qasper_report.py results/qasper-check.csv
python storage.py --device cuda --out results/storage-rtx5080
python storage_report.py results/storage-rtx5080 "$TRACE"
```

QASPER needs the tokenizer only. Append a local tokenizer directory to
qasper.py if offline. Expect 81 papers and 648 rows. The grouped QA controls
each generate 48 records. The storage benchmark writes a temporary file on
the output filesystem, precomputes all reference tensors, and checks bitwise
equality for every fetch. It uses macOS F_NOCACHE or Linux POSIX_FADV_DONTNEED
before reads on the respective platforms. On Linux the hint is advisory.
Keep this on a local filesystem. Log storage hardware and OS separately.
The timed output excludes the short, always-resident header. The application
byte counts come from successful reads, with no claim of device-level I/O.
Storage times on Mac were collected while the larger model was downloading.
Use a quiet system to replicate and compare paths on the same machine.

## 3B model replication

The larger model uses the [Qwen research license](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE).
Review its terms for your intended use. No weights are redistributed.
Use the same SQUAD environment and a fresh output directory. The scale
launcher sets a pinned revision and checks the two weights files if --local
is supplied. Reference inference uses FP16 and eager attention.

```bash
out=results/squad-3b-rtx5080
python scale.py qa --device cuda --out "$out"
python qa_report.py "$out"
python scale.py pooled --device cuda --out "$out"
python pooled_report.py "$out" | tee "$out/pooled.txt"
```

## Serving and comparisons

After the 0.5B grouped and context runs, execute the four-path benchmark
on an idle machine. With TRACE set to the grouped directory, the serving
runner checks scores against full-context cached states and against fresh
prefill for compact inputs. It uses the same storage API as storage.py.

```bash
python test_storage.py
python rank_loss.py "$TRACE"
python serve.py --device cuda --out results/serve-rtx5080
python serve_report.py results/serve-rtx5080 "$TRACE"
python model_report.py "$TRACE" results/squad-3b-rtx5080
```

Expect 48 serving files with four records each. rank_loss.py requires
round-robin and pooled controls. model_report.py requires the native
and 3B pooled runs and checks that both models received identical block
selections. On Mac use mps, the corresponding Mac directories and the
same local model path when offline.

## Render the manuscript

Run `python -m pip install typst==0.15.2` in a separate Python 3.12
environment, then run `python render.py` in the repository root. The
renderer supports the Markdown subset used by PAPER.md. Review the PDF
after editing tables, links or section headings. The numerical discussion
is authored from the recorded reports and does not update automatically.

The 3B round-robin control follows the scale run. Supply the same --local
3B path when offline.

```bash
out=results/squad-3b-rtx5080
python round3.py --device cuda --out "$out"
python round_report.py "$out" | tee "$out/round.txt"
python rank_loss.py "$out"
```

The second Mac file retrieval pass is in results/storage-repeat. Use a
fresh output directory for each repeat. The end-to-end test uses a single
randomized pass after warmup and checks the output scores for all 384
questions. The compact path recomputes prefill while all other paths
start from an existing article file.

## Check the saved measurements without inference

Run `bash verify.sh` in the reference Python environment. It uses temporary
copies for regenerated files and requires no model or raw dataset. The
checks cover the new analysis, including recorded source hashes where
available. They do not regenerate the primary inference measurements.
Exact textual comparisons may be sensitive to NumPy formatting changes.

## Nested context sweep

Reuse SQUAD and QASPER from the earlier sections. This is a standalone
0.5B run, independent of TRACE. Use a local filesystem and leave other
GPU work idle. Each topic creates one temporary 192 MiB KV file and
performs chunked prefill. The file is automatically removed when closed.

```bash
out=results/lengths-rtx5080
python lengths.py --device cuda --out "$out"
python lengths_report.py "$out" | tee "$out/report.txt"
```

Use mps, results/lengths-mac and --local /path/to/model for the Mac
reference. The runner resumes at topic boundaries and checks dependency
hashes. Expect 24 topic files, twelve executions per topic and twelve rows
in summary.csv. Compare union versus private first, then union versus
dense. These controls must produce identical answer strings. Unrestricted
selection may change answers. Keep cap, block width and stream count fixed
across devices. Each additional context block contains distractor text, so
do not interpret this sweep as a random distribution of evidence locations.

## Position and placement follow-ups

Use the same SQUAD file and QASPER archive. The position test uses the
training papers in that archive as distractors. It selects the other 24
SQuAD topics, so it requires no output from lengths.py. The transfer to
3B is exploratory. Its dense control uses full attention on eight streams
and can require substantial GPU memory. Run one model at a time. Preserve
the original batch size and FP16 for numerical comparisons.

```bash
set -euo pipefail
python test_positions.py
export POSITIONS=results/positions-rtx5080
large=results/positions-3b-rtx5080
python positions.py --device cuda --out "$POSITIONS"
python positions_report.py "$POSITIONS" | tee "$POSITIONS/report.txt"
python positions3.py --device cuda --out "$large"
python positions_report.py "$large" | tee "$large/report.txt"
python position_compare.py "$POSITIONS" "$large" | tee "$large/comparison.txt"
python position_figure.py "$POSITIONS" "$large"
out=results/placement-rtx5080
python placement.py --device cuda --out "$out"
python placement_report.py "$out" "$POSITIONS" | tee "$out/report.txt"
```

The placement command returns to the 0.5B model. For offline use add
--local to each inference command, using the checkpoint corresponding to
that model size. For the Mac references replace cuda with mps and the
rtx5080 suffix with mac. The 3B weights are subject to the research
license linked above. Each position experiment should contain 24 records
and seven conditions per topic. The placement experiment should contain
48 records across front and back layouts. It replays previously selected
blocks, so its timings exclude ranking. The three rotated access methods
must give identical answers within a layout. The front layout is checked
against the original position run on the same device.

Regenerate the length plot with `python length_figure.py results/lengths-mac`.
If the direct RoPE test fails, inspect the model implementation and
transformers version before interpreting the rotation conditions. These
scripts assume Qwen2's default split-half rotary embedding. They are not
a generic correction for models with other position encodings.

## Isolate the location of the position gap

After both position sweeps, keep SQUAD and QASPER set. These runs rebuild
only the first 2,048 context tokens. The placement source is the matching
16,384-token experiment. For the Mac swap cuda for mps and the rtx5080
directory suffixes for mac. For offline inference use --local followed by
the matching 0.5B or 3B snapshot directory.

```bash
export POSITIONS=results/positions-rtx5080
python gap_control.py --device cuda --out results/gap-rtx5080
python gap_report.py results/gap-rtx5080 "$POSITIONS"
export POSITIONS=results/positions-3b-rtx5080
python gap_control.py --large --device cuda --out results/gap-3b-rtx5080
python gap_report.py results/gap-3b-rtx5080 "$POSITIONS"
python gap_figure.py results/gap-rtx5080 results/gap-3b-rtx5080
```

Expect 24 files per model. The base and question-only scores must match
the saved scores using the same selection on that device. If a different
kernel yields disagreement, preserve the failed context and report it.
Moving all positions together tests the effect of floating-point arithmetic.
Do not require identical decoded strings in that condition.
