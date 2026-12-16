# Quantization-Induced Decision Failures in a Driving Vision-Language Model: A Paired BF16-versus-INT4 Deployment Study

CMPE 249, Fall 2026, San José State University. Track: System / Deployment. Team: Ronak Patel, Bhagyesh Rathi, Akshay Kumar.

| | |
|---|---|
| Final report | LaTeX source in [report/main.tex](report/main.tex) (IEEE conference format, all figures drawn as vector graphics) |
| Demo video | [Demo video](#demo-video) |
| Recompute the tables and the figure | [REPRODUCE.md](REPRODUCE.md): about 15 minutes on a laptop, no GPU |

## What this project is

Four-bit quantization of a vision-language model usually costs only a few points of benchmark accuracy. This project asks what that average hides for a driving assistant. We serve Qwen2.5-VL-7B-Instruct at 16-bit precision (BF16) and as our own 4-bit AWQ checkpoint (INT4) in vLLM on one RTX 4090, send both models the same DriveBench questions under clean, no-image, low-light and fog conditions, and pair their answers question by question.

A *harmful flip* is a question that the BF16 model answered correctly and the INT4 model did not. "Correct" means matching the benchmark's reference answer; no driving outcome was measured. The *margin* is the gap between the probabilities the BF16 model gives to its two most likely answer letters.

## Main results

Final run of November 8, 2026: 838 questions from 116 held-out scenes, 1,064 multiple-choice answer pairs over the four conditions.

| Measurement | BF16 | INT4 |
|---|---|---|
| Multiple-choice accuracy (1,064 pairs) | 39.8% (424 correct) | 36.7% (390 correct) |
| Peak GPU memory | 19,400 MiB | 10,292 MiB (46.9% less) |
| Median latency per question | 2.10 s | 0.88 s (2.4 times faster) |
| Decode speed | 63.3 tokens/s | 168.4 tokens/s |

- **The average hides lost answers.** Of the 424 answers BF16 had right, 55 were wrong under INT4: a harmful-flip rate of 13.0% (95% interval 9.6% to 16.8%). In the other direction, 21 wrong answers became right, and 55 changed from one wrong answer to another.
- **The lost answers were the close calls.** This is the one pre-registered contrast that was detected. On clean images, INT4 lost 15 of the 47 correct answers whose BF16 margin was below 0.25, and 0 of the 59 with a larger margin (difference 0.319, adjusted 99% interval 0.140 to 0.512).
- **Not resolved.** The four other pre-registered contrasts (task, and each image condition against clean) did not exclude zero.
- **Free-text questions.** The LLM judge failed its pre-registered validation (it recognised 13 of 22 answers that the human labellers marked correct; the bar was 0.60). The free-text answers are therefore reported from human labels on 262 development answers only, and the final-set free-text answers remain unscored.
- **Not done.** The optional mitigation (keeping the most sensitive decoder layers at 16 bits) was not executed.

All tables are in [results/final/tables.md](results/final/tables.md); the figure is [results/final/figures/fh_by_margin.svg](results/final/figures/fh_by_margin.svg).

## Demo video

[Watch the demo video on Google Drive](https://drive.google.com/file/d/1ajp-sttEyp0rd75aKZ4OglEMukdNHmeI/view?usp=sharing) (1:58).

[Recording transcript](video/SCRIPT.md), exported from Loom’s automatic transcription.

## Project structure

```
README.md                      this file
REPRODUCE.md                   step-by-step recomputation of the tables and the figure from a fresh clone
HISTORY.md                     dated working notes, September to November 2026
report/main.tex                final report, LaTeX
REPORT.md                      earlier Markdown draft of the report (November 23, 2026)
PROTOCOL.md                    execution protocol: serving flags, prompt, scoring rules, statistics, freeze
PILOT.md                       runbook of the GPU sessions: setup, data, serving, runs, profiling
B_LITERATURE_SURVEY.md         course item B
C_PROJECT_PROPOSAL.md          course item C
D_AI_NOVELTY_FEASIBILITY_AUDIT.md   course item D
TEAM_REVIEW.md, WEEK9_ANALYSIS_PLAN.md   decision records (history)
config/                        pilot.yaml (every setting in one place), vqa512.yaml (512-token amendment)
prompt.txt                     DriveBench system prompt, verbatim
src/qflip/                     the Python package: DriveBench adapter, vLLM client, pairing and flip classes,
                               scene bootstrap, planned contrasts, judge, provenance records, freeze guards
scripts/                       pipeline steps 00 to 20, data downloads, quantization, the run-matrix driver
tests/                         147 offline unit tests (pytest)
manifests/                     frozen configuration and protocol, scene split, quantization recipe,
                               serving manifests, GPU session notes, label sheets, labelling guide
results/                       recorded answers and analysis outputs (see "Results in this repository")
logs/                          selected run logs
video/                         demo video material: storyboard, transcript, and the class presentation deck (.pptx)
requirements-analysis.txt      pinned packages for the analysis and the tests
pyproject.toml                 package definition
```

A file-by-file description of `src/qflip/` and `scripts/` is at the [end of this page](#code-reference).

## Environment setup

### A. Analysis and tests (any laptop, no GPU)

Needs `git`, Python 3.12 (other versions from 3.10 may work but were not tried) and a `bash` or `zsh` terminal (Linux, macOS, or WSL on Windows).

```bash
git clone https://github.com/bhagyeshrathi07/Quantization-under-sensor-corruption.git
cd Quantization-under-sensor-corruption
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python -m pip install --no-deps -e .
python scripts/download_drivebench.py --json-only    # benchmark question files only: about 31 MB, no images
```

The last line is needed because the frozen configuration records the fingerprint of the benchmark's question file, and the tests and analysis scripts check it.

### B. Running the models (one 24 GB GPU)

The study used one rented NVIDIA RTX 4090 with vLLM 0.33.0, PyTorch 2.14.0 (CUDA 13.0 build) and Transformers 5.20.2. The INT4 checkpoint was built in a separate environment with llm-compressor 0.15.0. The complete package list of the serving environment is in [manifests/requirements_frozen.txt](manifests/requirements_frozen.txt), and the host is described in [manifests/machine.txt](manifests/machine.txt).

The setup commands used in the GPU sessions are in [PILOT.md](PILOT.md), section 0. They are a record of what was run. Rebuilding the frozen environment on a new machine from these files has not been verified.

## How to run

### 1. Tests

```bash
python -m pytest -q
```

Expected: `147 passed`.

### 2. Check that your copy matches the frozen study configuration

```bash
python scripts/freeze_config.py --check
python scripts/freeze_config.py --check --amendment vqa512
```

Expected: `freeze check passed` twice.

### 3. Recompute the main analysis from the recorded answers

```bash
mkdir -p ../qflip_repro_out
F=results/final
python scripts/05_compare_flips.py \
  $F/{bf16,int4}_clean.jsonl $F/{bf16,int4}_NoImage.jsonl \
  $F/{bf16,int4}_LowLight.jsonl $F/{bf16,int4}_Fog.jsonl \
  --contrasts --by cell n_views margin condition --out ../qflip_repro_out/compare.json
```

This takes about 10 seconds. The first summary line reads:

```
all   n=1064 scenes=116  acc 0.398->0.367 ...  harm=55 ben=21 neut=55  F_h=0.130 [0.096, 0.168]
```

and the written file is byte-identical to [results/final/compare.json](results/final/compare.json). The output goes outside the repository on purpose: the committed result files are the frozen record and are never regenerated in place.

Every other output (deployment profile, stability, tables T1 to T7, the figure, the failure examples, the judge calibration, the free-text tables) has its command in [REPRODUCE.md](REPRODUCE.md), together with the comparison against the committed files.

### 4. Run the models again (GPU)

This is the sequence that produced the results. It needs the full data (section "Datasets and checkpoints") and a rebuilt INT4 checkpoint, and it has not been re-run since the GPU instance was deleted.

```bash
python scripts/download_drivebench.py              # question files and DriveBench.zip (7.2 GB, corrupted images)
python scripts/download_clean_images.py            # clean nuScenes keyframes from the public mirror

# INT4 checkpoint, in its own environment (about 8 minutes on the RTX 4090)
uv venv .venv-quant --python 3.12 && VIRTUAL_ENV=$PWD/.venv-quant uv pip install -e ".[quant]"
TOKENIZERS_PARALLELISM=false .venv-quant/bin/python scripts/quantize_awq.py

DRY_RUN=1 bash scripts/run_matrix.sh               # prints the 8 runs: 2 precisions x 4 conditions
INT4_MODEL=checkpoints/qwen2.5-vl-7b-awq-w4a16-g128 bash scripts/run_matrix.sh
```

`run_matrix.sh` starts the vLLM server for one precision, runs every condition, stops the server, and repeats for the other precision. Serving flags, the prompt and the scoring rules are specified in [PROTOCOL.md](PROTOCOL.md); the session-by-session commands are in [PILOT.md](PILOT.md).

## Datasets and checkpoints

No model weight is stored in this repository, and no camera image except three nuScenes frames inside the class presentation deck (`video/Quantization Decision Failures Talk.pptx`, slides 3, 4 and 11, credited on its image-credits slide; nuScenes is licensed CC BY-NC-SA 4.0, which differs from this repository's Apache-2.0 license). The scripts fetch images and weights from the public sources below.

| Item | Source | Use in this study |
|---|---|---|
| DriveBench questions (`drivebench-test.json`: 1,461 questions, 174 scenes) | Hugging Face dataset [drive-bench/arena](https://huggingface.co/datasets/drive-bench/arena) | All runs. Fetched by `scripts/download_drivebench.py`. |
| DriveBench corrupted images (`DriveBench.zip`, 7.2 GB) | [Google Drive file](https://drive.google.com/file/d/1_MqbX1oXH9S55eC0r_rZvvaoAD5GVOyW/view) named in the DriveBench data instructions | Low-light and fog conditions. Fetched by the same script. |
| DriveBench code, rubric prompts and scene descriptions | [worldbench/DriveBench](https://github.com/worldbench/DriveBench), [drive-bench/toolkit](https://github.com/drive-bench/toolkit) | Prompt, scoring rules, judge templates. |
| Clean camera frames (nuScenes keyframes) | [nuScenes](https://www.nuscenes.org/); public mirror `s3://motional-nuscenes` on the AWS Open Data registry (no account, CC BY-NC-SA 4.0) | Clean condition. Fetched by `scripts/download_clean_images.py`. |
| Base model, BF16 | [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), revision `cc594898137f460bfe9f0759e9844b3ce807cfb5` | The reference model, and the source of our INT4 checkpoint. |
| Official AWQ checkpoint | [Qwen/Qwen2.5-VL-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-AWQ) | Pilot and reference measurements only (`results/reference_official/`). Not study data. |
| **Our INT4 checkpoint** (AWQ, 4-bit weights, 16-bit activations, group size 128) | **Not available.** | See below. |

**The study's INT4 checkpoint no longer exists.** It was built on November 3, 2026 on a rented GPU instance and was not copied off before the instance was deleted. What remains is its recipe: [scripts/quantize_awq.py](scripts/quantize_awq.py) and the manifest [manifests/quantize_qwen2.5-vl-7b-awq-w4a16-g128.json](manifests/quantize_qwen2.5-vl-7b-awq-w4a16-g128.json), which records the tool versions, the calibration question list and the checkpoint's fingerprint. Whether a rebuild reproduces the original checkpoint has not been tested. All reported numbers can be recomputed from the recorded answers without it.

## Results in this repository

| Folder | Content |
|---|---|
| `results/final/` | The study. Eight answer files (2 precisions, 4 conditions, 838 questions each) with their provenance records, the flip analysis `compare.json`, tables `tables.md`, the figure, the complete table of the 1,064 classified pairs `pairs_export.csv`, beneficial-flip rates, and the selected failure examples. |
| `results/profile/` | Three profiling sessions per precision and the pooled summary. |
| `results/stability/` | Three repeated runs per precision on a development slice (no multiple-choice answer changed between repeats). |
| `results/dev_vqa512/` | Development free-text answers at 512 tokens, the judge replies, the labelling key and the judge calibration (not accepted). |
| `results/dev/`, `results/pilot/`, `results/pilot_ownawq/` | Earlier development and pilot runs. Not study data. |
| `results/reference_official/` | Measurements on the official AWQ checkpoint, kept as a reference. Not study data. |

The human labels for the free-text answers are in `manifests/judge_label_sheet_2026-11-17.*.csv`, one file per labeller, with the labelling guide in [manifests/labelling_guide.md](manifests/labelling_guide.md).

## Reproducibility status

- Every result file carries a provenance record (input hashes, checkpoint fingerprint, code revision), and the analysis scripts refuse files that do not match the frozen configuration ([manifests/config_frozen.yaml](manifests/config_frozen.yaml), frozen November 8, 2026; amendment for 512-token free-text answers frozen November 17).
- The instructions in [REPRODUCE.md](REPRODUCE.md) were first run on December 5, 2026 in a fresh clone by the team member who ran the study. On December 15, 2026 a second team member (Bhagyesh Rathi), who had not run the study, repeated them from a fresh clone on another machine (a Linux virtual machine on a MacBook Pro, Python 3.12.16, with an AI assistant executing the commands). The flip analysis, the pooled profile, both stability summaries, the tables, the figure and the pair table were byte-identical to the committed files; the other outputs differed only in timestamps, revision identifiers and file paths. Run log: [manifests/reproduction_2026-12-15_bhagyesh.md](manifests/reproduction_2026-12-15_bhagyesh.md).
- Code, configuration, tests and results have not changed since commit `67fe775` (November 30, 2026). Later commits add documents only.
- Not reproducible from this repository: the model inference itself (see "Datasets and checkpoints").

## Contributions

**How we worked.** The three of us worked on the project together, in person. Coding was done mainly on one laptop (Ronak's, the only one with a subscription to the AI coding assistant), so nearly all commits carry one name. The commit history therefore does not show the division of work.

Areas of responsibility:

- **Ronak Patel:** quantization pipeline and INT4 checkpoint, vLLM serving and the GPU host, profiling, GPU sessions, judge proxy.
- **Akshay Kumar:** DriveBench adapter, prompt and view handling, scorer integration, flip classification.
- **Bhagyesh Rathi:** repository setup, manifests and scene split, run logging and provenance schema, bootstrap statistics.

Work each member did alone and committed under their own name:

- the free-text labels, one block each (Ronak items D001 to D088, Bhagyesh D089 to D175, Akshay D176 to D262);
- the independent fresh-clone reproduction of the analysis and its run log (Bhagyesh, December 15, 2026);
- the demo video and its transcript (Akshay, December 15, 2026).

Done by all three together: agreement on the labelling guide before labelling; the consensus discussion that settled the 30 disagreements between human and model labels; the class presentation of December 1, 2026.

The analysis code, freeze mechanics, judge calibration and labelling tools were developed with AI assistance (Claude) and reviewed round by round by a second model (Codex). The findings of each review and their resolutions are recorded in the protocol's change log.

## Documents

| File | Purpose |
|---|---|
| [B_LITERATURE_SURVEY.md](B_LITERATURE_SURVEY.md) | Course item B: literature and state-of-the-art survey. |
| [C_PROJECT_PROPOSAL.md](C_PROJECT_PROPOSAL.md) | Course item C: project proposal. |
| [D_AI_NOVELTY_FEASIBILITY_AUDIT.md](D_AI_NOVELTY_FEASIBILITY_AUDIT.md) | Course item D: AI novelty and feasibility audit. |
| [PROTOCOL.md](PROTOCOL.md) | Exact execution protocol: checkpoints, serving flags, prompt, scoring rules, flip classes, statistics, record schema, provenance and freeze mechanics. |
| [REPORT.md](REPORT.md) | Markdown draft of the report (November 23, 2026), the source text of the LaTeX report. |
| [PILOT.md](PILOT.md) | Runbook: setup, data, serving, smoke test, runs, stability, profile, notes on the GPU hosts. |
| [TEAM_REVIEW.md](TEAM_REVIEW.md), [WEEK9_ANALYSIS_PLAN.md](WEEK9_ANALYSIS_PLAN.md) | Decision records with their reasons (history; see the closure note at the top of each). |
| [manifests/gate_week5.md](manifests/gate_week5.md) | Week-5 baseline gate: pilot measurements and the findings that changed the protocol. |
| [manifests/judge_calibration_2026-11-22.md](manifests/judge_calibration_2026-11-22.md) | The judge calibration and why the judge was not accepted. |
| [video/Quantization Decision Failures Talk.pptx](video/Quantization%20Decision%20Failures%20Talk.pptx) | Slides of the class presentation of December 1, 2026. |
| [HISTORY.md](HISTORY.md) | Dated working notes, oldest first. |

## Scope and status (December 15, 2026)

**Scope.** Qwen2.5-VL-7B-Instruct at BF16 versus INT4 (AWQ) in vLLM on DriveBench, in the clean condition plus a three-condition stress test (low light, fog, no image); per-question flip classification with breakdowns by task, margin, view count and condition; matched latency and memory measurements. Removed on September 29, 2026 after instructor feedback: the camera-based occupancy perception strand, the full corruption matrix, and GPU energy as a required measurement. No Jetson was used.

**Done.**
- The paired multiple-choice study: own INT4 checkpoint (built November 3), core freeze of November 8, the 8-run matrix on 838 questions from 116 scenes with zero errors, 1,064 multiple-choice pairs, five pre-registered contrasts, three profiling sessions per precision and the stability floor.
- Free-text questions: the 512-token amendment (November 16 and 17), 262 development answers labelled, and the judge calibration, which was not accepted (November 22 and 23).
- The class presentation (December 1), the LaTeX report source in `report/`, and the reproduction guide.

**Not done.**
- Mitigation (optional in the proposal; skipped with the instructor's agreement) and the result explorer.
- The final 512-token free-text run and the judging of the matrix (cancelled when the calibration was not accepted). No judge freeze was written.
- Four smaller commitments of the proposal, found in the audit of November 30: the independent double review of 100 answer pairs; the comparison of the vLLM adapter against Transformers; a container image with a pinned digest (package versions and host details are pinned instead); and the pilot of the higher image budget (dropped before the freeze, see PROTOCOL section 2). Two more that the audit found were supplied on November 30 as later outputs of `scripts/20_later_outputs.py`, without regenerating any frozen file: the complete table of the 1,064 classified pairs and the beneficial-flip rates with intervals.
- A verified rebuild of the INT4 checkpoint (see "Datasets and checkpoints").

## Code reference

Package `qflip`, Python 3.12, vLLM.

<details>
<summary>File-by-file description of <code>src/qflip/</code> and <code>scripts/</code></summary>

```
config/pilot.yaml                  every tunable in one place; frozen copy goes to manifests/ at the freeze
prompt.txt                         DriveBench system prompt, verbatim
src/qflip/drivebench.py            annotations, view selection, prompt building, corruption paths, MCQ normalization
src/qflip/client.py                vLLM OpenAI-compatible client: logprobs, option margin, streaming for TTFT
src/qflip/runner.py                one question in, one result record out (shared by all run scripts)
src/qflip/flips.py                 pairing (MCQ and judged VQA), flip classes, paired bootstrap over scenes, coverage rule
src/qflip/contrasts.py             the five prespecified F_h contrasts: paired scene bootstrap, raw and Bonferroni intervals, support rule
src/qflip/judge.py                 DriveBench rubric judge: description lookup, prompt fill, score parsing, sidecars
src/qflip/judge_prompts.py         released judge templates, verbatim
src/qflip/provenance.py            result-file sidecars (input hashes, checkpoint fingerprint), resume compatibility, live-server check
src/qflip/freeze.py, guard.py      core freeze (frozen config + protocol snapshot) and the run/analysis guards that enforce it
src/qflip/report.py                coverage per cell, harmful examples, pooled deployment profile (pooling rule)
src/qflip/tables.py                report tables T1-T7 as markdown; formatting only
src/qflip/versions.py              the one runtime-version collector (module __version__, build tag kept) for the serve manifest and the freeze
src/qflip/split.py, stats.py, gpu.py, records.py
scripts/download_drivebench.py     annotations + visual descriptions (HF, toolkit) + corruption images (Google Drive zip)
scripts/download_clean_images.py   clean nuScenes keyframes streamed from the public AWS mirror
scripts/00_check_machine.sh        host facts -> manifests/machine.txt
scripts/01_serve.sh bf16|int4      vllm serve with the protocol's flags, equal KV-cache bytes
scripts/02_smoke_request.py        one six-view request: tokens per view, logprobs, margin, memory
scripts/03_smoke_drivebench.py     N or all questions per (precision, condition), resumable, --split
scripts/04_scene_split.py          calibration / development / final scene manifest
scripts/exclude_exposed_scenes.py  record final scenes a pilot inspected -> manifests/scene_exclusions.json
scripts/freeze_config.py           write / check the core freeze (pins, exact runtime builds, checkpoint fingerprint, snapshot)
scripts/runtime_versions.py        serve-manifest version lines from qflip.versions (called by 01_serve.sh)
scripts/freeze_judge.py            write / check the judge freeze (settings, threshold, template and system-line hashes)
scripts/05_compare_flips.py        flips with bootstrap CIs, breakdowns, contrasts, coverage per cell, harmful examples; --vqa; --out JSON
scripts/06_stability.py            three-repeat slice: nondeterminism floor
scripts/07_profile.py              TTFT, latency percentiles, decode tok/s, peak memory per session; --report pools sessions (--out JSON)
scripts/08_judge_vqa.py            VQA rubric judge (released prompts, settings hashed into each record, --compat-check, replicates), resumable sidecars
scripts/09_tables.py               markdown tables T1-T7 from the 05, 07 and 06 JSON outputs
scripts/10_build_label_sheet.py    blind label sheet for the judge calibration (development answers under the core freeze only; one item per VQA answer, shuffled; one copy per labeller; key kept apart; never overwritten)
scripts/11_calibrate_judge.py      --labels-only: pre-discussion agreement and Fleiss' kappa from the label columns alone (consensus columns not read); full: decision 4 against the consensus labels on the items whose assigned labellers have finished (one human per item under manifests/judge_label_sheet_2026-11-17.assignment.json, every labeller on every item when there is no assignment; issued items, sheet order, displayed text and answers bound by digest; agreement curve, leave-one-scene-out acceptance on judge.acceptance as exact fractions, sensitivity rows)
scripts/12_merge_label_copies.py   merge the labellers' copies into the master sheet (same items, order and text; conflicts refused)
config/explore_512tok.yaml         exploratory copy of the pilot config at the released 512-token decoding length (manifests/explore_512tok_2026-11-16.md); never study data
config/vqa512.yaml                 the VQA amendment: pilot config with max_tokens 512, frozen separately (freeze_config.py --amendment vqa512); 03/05/08/10/11 take --amendment vqa512, run_matrix.sh AMENDMENT=vqa512
scripts/13_label_ui.py             local browser tool for labelling one person's copy (manifests/labelling_guide.md beside each item; the labeller's assigned block, in order; reference words highlighted in the model answer; backed-up atomic writes of the label column only; --check); --consensus: the discussion mode on the master sheet (human and model labels with reasons side by side, consensus and comment per item, "accept the human label on every agreed item"; writes the consensus columns only)
scripts/14_llm_label.py            side study: a model labels its own copy under the same guide (prompts per batch; --backend codex; never merged into the master sheet)
scripts/15_label_assignment.py     who labels which items: contiguous blocks in sheet order, written beside the sheet and picked up by 13 and 11
scripts/16_disagreements.py        a human's disagreements with the model labellers, with the models' reasons, for the consensus discussion (only after every block is complete)
scripts/17_vqa_tables.py           report tables V1-V4 from the consensus sheet, its key and the calibration JSON (human-adjudicated VQA correctness per cell and precision, paired outcomes, calibration summary, labellers against the consensus)
scripts/19_figures.py              report figure F1 (harmful-flip rate by BF16 margin bin with intervals and counts) as SVG from 05's JSON
scripts/20_later_outputs.py        outputs added after the primary analysis, beside the frozen files, which are not rewritten: pairs_export.csv (every classified MCQ pair, one row per question and condition) and beneficial_rates.json (F_b = beneficial flips / BF16-incorrect pairs with scene-bootstrap intervals under the recorded group settings)
scripts/18_failure_examples.py     harmful MCQ flips for the report from 05's JSON and the raw answers (lowest BF16 margin first, caps per cell and condition; question, options, both answers, option probabilities, image paths with what is missing locally)
scripts/serve_judge.sh             open-weights judge on a second vLLM port for the VQA judge trial (any OpenAI-compatible endpoint works via --base-url)
scripts/host_pull.sh               update the GPU host's checkout: backs up colliding untracked and modified files, fast-forwards, compares
scripts/quantize_awq.py            own AWQ W4A16 checkpoint with llm-compressor, calibration-split prompts, manifest
scripts/run_matrix.sh              serve -> all conditions -> stop, per precision; resumable; DRY_RUN=1 prints the plan
scripts/rescore.py                 recompute MCQ fields after a rule change
scripts/vast_setup.sh, hpc_pilot.sbatch
tests/                             147 offline unit tests (pytest)
```

</details>
