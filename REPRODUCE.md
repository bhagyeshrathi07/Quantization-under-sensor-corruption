# Reproducing the analysis from a fresh clone

This document lets someone who did not run the study recompute its tables and its figure from the records kept in this repository, on an ordinary laptop, and check that they match the committed files.

**What this covers.** Every number in the report's tables comes from an analysis script that reads recorded files: the two models' answers, the judge replies, the human labels and the profiling logs. Those scripts run on a CPU in a few minutes.

**What this does not cover.** It does not run either model. Running the models needs a 24 GB GPU, and the 4-bit checkpoint used in the study no longer exists (it was on a rented GPU instance that was deleted; its recipe is recorded in `manifests/quantize_qwen2.5-vl-7b-awq-w4a16-g128.json`, but a rebuild has not been verified). So this is a reproduction of the analysis, not of the inference.

## What you need

- A terminal with `bash` or `zsh`: Linux, macOS or WSL on Windows. (Git Bash on Windows may work; it has not been tried.)
- `git` and Python 3.12. Other Python 3 versions from 3.10 may work but were not tried.
- About 200 MB of disk space and an internet connection (for the Python packages and one 31 MB download of the benchmark's question files).
- About 15 minutes.

No GPU, no account, no API key, and no camera images are needed.

## Steps

Run the commands in order, from the top of the cloned repository. Each step says what you should see. If a step does not show what is written here, stop and write down what you saw; that is a finding, not a mistake on your side.

### 1. Clone and record the commit

```bash
git clone https://github.com/bhagyeshrathi07/Quantization-under-sensor-corruption.git
cd Quantization-under-sensor-corruption
git rev-parse --short HEAD
python3 --version
```

Write down the commit and the Python version; they go into your run log.

### 2. Create the pinned environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python -m pip install --no-deps -e .
```

`requirements-analysis.txt` pins the exact package versions the committed tables were last regenerated with. The second `pip` line installs this repository's own package, `qflip`.

### 3. Download the benchmark's question files

```bash
python scripts/download_drivebench.py --json-only
```

This fetches the DriveBench question files from Hugging Face into `data/` (16 JSON files, about 31 MB) and one description file from the DriveBench toolkit. It does not download any image. The analysis needs `data/drivebench-test.json` because the frozen configuration records that file's fingerprint and the scripts check it.

### 4. Run the tests

```bash
python -m pytest -q
```

Expected: `147 passed`. (If you run the tests before step 3, one test fails and four are skipped, because the question file is missing.)

### 5. Check the freeze

```bash
python scripts/freeze_config.py --check
python scripts/freeze_config.py --check --amendment vqa512
```

Expected: `freeze check passed (2026-11-08T00:06:06+00:00, commit 7dfd1388)` and `freeze check passed (2026-11-17T18:40:39+00:00, commit 6cb21a9d), amendment vqa512 ...`. This confirms that the configuration, the scene split, the exclusion list, the prompt and the question file you downloaded are the ones the study was frozen with.

### 6. Recompute everything into a folder outside the repository

The outputs go to `../qflip_repro_out`, so nothing committed is overwritten.

```bash
OUT=../qflip_repro_out
mkdir -p "$OUT"
F=results/final

# 6a. The flip analysis and the five planned contrasts (about 10 seconds)
python scripts/05_compare_flips.py \
  $F/{bf16,int4}_clean.jsonl $F/{bf16,int4}_NoImage.jsonl \
  $F/{bf16,int4}_LowLight.jsonl $F/{bf16,int4}_Fog.jsonl \
  --contrasts --by cell n_views margin condition --out "$OUT/compare.json"

# 6b. The deployment profile, pooled over the three sessions per precision
P=results/profile
python scripts/07_profile.py --report \
  $P/bf16_clean_s1.json $P/bf16_clean_s2.json $P/bf16_clean_s3.json \
  $P/int4_clean_s1.json $P/int4_clean_s2.json $P/int4_clean_s3.json \
  --reference results/reference_official/profile/bf16_clean_s1.json \
              results/reference_official/profile/int4_clean_s1.json \
  --out "$OUT/pooled.json"

# 6c. The stability floor (works on a copy, so the committed summaries are untouched)
cp -r results/stability "$OUT/stability"
python scripts/06_stability.py --precision bf16 --report --out-dir "$OUT/stability"
python scripts/06_stability.py --precision int4 --report --out-dir "$OUT/stability"

# 6d. Tables T1 to T7 and Figure 1
python scripts/09_tables.py --compare "$OUT/compare.json" --profile "$OUT/pooled.json" \
  --stability "$OUT/stability/bf16_clean.summary.json" "$OUT/stability/int4_clean.summary.json" \
  --harmful-limit 15 --out "$OUT/tables.md"
python scripts/19_figures.py --compare "$OUT/compare.json" --out-dir "$OUT/figures"

# 6e. The failure examples (prints "41 image file(s) missing locally"; that is expected)
python scripts/18_failure_examples.py --compare "$OUT/compare.json" --results results/final \
  --out "$OUT/failure_examples.md" --json "$OUT/failure_examples.json"

# 6f. The pair table and the beneficial-flip rates
python scripts/20_later_outputs.py --out-dir "$OUT"

# 6g. The judge calibration and the free-text tables
D=results/dev_vqa512
python scripts/11_calibrate_judge.py $D/bf16_clean.jsonl $D/int4_clean.jsonl \
  --sheet manifests/judge_label_sheet_2026-11-17.csv --key $D/label_sheet_key.json \
  --amendment vqa512 --out "$OUT/judge_calibration.json"
python scripts/17_vqa_tables.py --sheet manifests/judge_label_sheet_2026-11-17.csv \
  --key $D/label_sheet_key.json --calibration "$OUT/judge_calibration.json" \
  --models fable astra --out "$OUT/vqa_tables.md"
```

Things you should see on the way: step 6a prints `provenance ok: split=final (confirmatory), 8 files`, the line `harm=55 ben=21 neut=55  F_h=0.130 [0.096, 0.168]`, and contrast `C1` with `F_h 0.319 ... vs 0.000`. Step 6g ends with `NOT ACCEPTED ... held-out recall on human-correct items 0.591 below 0.60`.

### 7. Compare with the committed files

```bash
same() { cmp -s "$1" "$2" && echo "IDENTICAL  $1" || echo "DIFFERENT  $1"; }

same results/final/compare.json                 "$OUT/compare.json"
same results/profile/pooled.json                "$OUT/pooled.json"
same results/stability/bf16_clean.summary.json  "$OUT/stability/bf16_clean.summary.json"
same results/stability/int4_clean.summary.json  "$OUT/stability/int4_clean.summary.json"
same results/final/tables.md                    "$OUT/tables.md"
same results/final/figures/fh_by_margin.svg     "$OUT/figures/fh_by_margin.svg"
same results/final/pairs_export.csv             "$OUT/pairs_export.csv"

diff results/final/failure_examples.md          "$OUT/failure_examples.md"
diff results/final/failure_examples.json        "$OUT/failure_examples.json"
diff results/final/beneficial_rates.json        "$OUT/beneficial_rates.json"
diff results/final/pairs_export.info.json       "$OUT/pairs_export.info.json"
diff results/dev_vqa512/judge_calibration.json  "$OUT/judge_calibration.json"
diff results/dev_vqa512/vqa_tables.md           "$OUT/vqa_tables.md"

git status --short
```

Expected result:

| File | Expected |
|---|---|
| `compare.json`, `pooled.json`, the two stability summaries, `tables.md`, `fh_by_margin.svg`, `pairs_export.csv` | `IDENTICAL`, byte for byte |
| `failure_examples.md`, `failure_examples.json` | one difference each: the line that names the source file shows your `$OUT/compare.json` path |
| `beneficial_rates.json`, `pairs_export.info.json` | two lines differ: `created`, `code_revision` (a third, `code_dirty`, differs only if your clone has uncommitted or untracked changes) |
| `judge_calibration.json` | one line differs: `created` |
| `vqa_tables.md` | one line differs: the `Source:` line shows your `$OUT/judge_calibration.json` path |
| `git status --short` | prints nothing: no committed file was changed |

Any other difference means the analysis did not reproduce on your machine. Keep the `diff` output.

### 8. Check a few numbers by eye

Open `../qflip_repro_out/tables.md` and confirm these against the report:

- T2: the four condition rows add up to 55 harmful, 21 beneficial and 55 neutral. (T2 has no pooled row; the pooled accuracy, 0.398 for BF16 and 0.367 for INT4, is in the first summary line that step 6a prints.)
- T3, contrast C1: 0.319 against 0.000, adjusted 99% interval `[+0.140, +0.512]`, marked `assessed *` (the star means the adjusted interval excludes zero; the report calls this "detected"). The other four contrasts are marked `assessed` without a star ("not resolved" in the report).
- T4, by margin: harmful flips 53, 2 and 0 from the lowest to the highest bin.
- T6: peak memory 19400 and 10292 MiB; median latency 2.10 and 0.88 seconds.

## What to hand in

Write a short run log and commit it yourself as `manifests/reproduction_<date>_<your-name>.md`. It should state, in your own words:

1. Who ran it, on which date, on what machine and operating system.
2. The commit from step 1 and the Python version.
3. For each of steps 4, 5 and 7: what you saw. Paste the output of step 7.
4. Anything that differed from this document, anything that was unclear, and how long it took.
5. One sentence saying what was reproduced (the analysis, from the recorded answers) and what was not (the model inference).

If a step in this document was wrong or unclear, fix this document in the same commit.

## Status of this document

The commands above were run on December 5, 2026 in a fresh local clone of commit `67fe775` (Python 3.12.3, Linux under WSL2), by the person who also ran the study; every file matched as the table in step 7 says. That run only tested these instructions and is not an independent reproduction.

The independent run was done on December 15, 2026 by Bhagyesh Rathi, who did not run the study, in a fresh clone of commit `e4464c3` on another machine; the log is `manifests/reproduction_2026-12-15_bhagyesh.md`. Everything matched. Three statements of this document were wrong and were corrected after that run: the number of differing lines in the two information files (two, not three), the pooled row that table T2 does not have, and the status words in table T3. One side effect was also noted: the tests create three empty `manifests/*.csv.lock` files, which git ignores.
