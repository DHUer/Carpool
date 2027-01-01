# Restart Carpool on the RTX 5080

The reference run lives in [results/mac-full](results/mac-full). Keep it unchanged.
This is an inference checkpoint. No model was trained. The scripts recreate the
synthetic inputs and load Qwen/Qwen2.5-0.5B-Instruct at Hugging Face revision
`7ae557604adf67be50417f59c2c2f167def9a775`. The Mac used a local snapshot.
Its model.safetensors SHA-256 was
`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.
Weights and virtual environments are excluded from Git.

## Second data point

Run in Linux or WSL2 with Bash, a recent NVIDIA driver and Python 3.12.
Use a CUDA build of PyTorch supporting Blackwell (sm_120). The following uses
the CUDA 12.8 wheel index. The Mac used PyTorch 2.16.0 and NumPy 2.6.0.
Record any version differences when comparing results. CUDA has not been tested here.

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
