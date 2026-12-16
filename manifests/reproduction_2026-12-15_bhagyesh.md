# Fresh-clone reproduction of the analysis, 2026-12-15, Bhagyesh

Run log for `REPRODUCE.md`. Everything below is what happened in this run; nothing was patched to make a step pass.

## 1. Who, when, where

- **Who:** Bhagyesh Rathi (team member; did not run the study). The commands were executed for me by Claude (an AI assistant) on my computer, at my direction, following `REPRODUCE.md` step by step.
- **Date:** 2026-12-15, 16:32 to 16:52 PST (2026-12-16 00:32 to 00:52 UTC).
- **Machine and OS:** MacBook Pro. The commands did not run in macOS itself: they ran in Claude's sandboxed Linux VM on the MacBook Pro (Ubuntu 22.04.5 LTS, kernel 6.8.0-149, aarch64, 4 CPUs, about 3 GB RAM, bash), with my Desktop folder mounted. No GPU, no account, no API key.
- **Where:** a new clone at `~/Desktop/Quantization-fresh-clone-2026-12-15` (not my existing working copy). Output went to `~/Desktop/qflip_repro_out`, i.e. `../qflip_repro_out` as the document says.

## 2. Commit and Python

- Commit: `e4464c3` (`e4464c3ff7c7d48f874dbc023a686c61e686f344`), branch `main`.
- Python: **3.12.16** in the virtual environment. The VM's system `python3` was 3.10.12, so Python 3.12.16 was installed with `uv python install 3.12` and the environment was created with that interpreter (`<python3.12> -m venv .venv`) instead of the literal `python3 -m venv .venv`.
- All 35 pins in `requirements-analysis.txt` installed; `pip freeze` matched the pin file exactly. `pip install --no-deps -e .` installed `qflip 0.0.1`.

## 3. What I saw

### Step 3 (download)

First attempt failed: `httpx2.ProxyError: 403 host is not on the allow list`, exit 1, `data/` empty. Cause: the sandbox's network allowlist did not include `huggingface.co`. The run was stopped there. After I allowed the host in Claude's settings, the same command was rerun unchanged and passed: 16 JSON files from `drive-bench/arena` plus `data/visual_description.json`, 31 MB.

### Step 4 (tests)

```
147 passed in 14.54s
```

Matches the document (`147 passed`).

### Step 5 (freeze)

```
freeze check passed (2026-11-08T00:06:06+00:00, commit 7dfd1388)
freeze check passed (2026-11-17T18:40:39+00:00, commit 6cb21a9d), amendment vqa512 on core freeze 2026-11-08T00:06:06+00:00
```

Matches the document.

### Step 6 (recompute)

Every command exited 0. The lines the document says to look for all appeared:

- 6a: `provenance ok: split=final (confirmatory), 8 files, frozen 2026-11-08T00:06:06+00:00`
- 6a: `all  n=1064 scenes=116  acc 0.398->0.367 d=-0.032 [-0.050, -0.014]  harm=55 ben=21 neut=55  F_h=0.130 [0.096, 0.168]  change=0.123 [0.101, 0.147]`
- 6a: `C1  margin [0,0.25) vs other margin bins: F_h 0.319 (n=133, ref-correct 47/41 scenes) vs 0.000 (n=133, ref-correct 59/47 scenes)  Δ=+0.319 95% [+0.184, +0.464] 99%B [+0.140, +0.512]`
- 6e: `41 image file(s) missing locally` (expected)
- 6g: `NOT ACCEPTED (...): held-out recall on human-correct items 0.591 below 0.60`

### Step 7 (compare with the committed files), full output

```
IDENTICAL  results/final/compare.json
IDENTICAL  results/profile/pooled.json
IDENTICAL  results/stability/bf16_clean.summary.json
IDENTICAL  results/stability/int4_clean.summary.json
IDENTICAL  results/final/tables.md
IDENTICAL  results/final/figures/fh_by_margin.svg
IDENTICAL  results/final/pairs_export.csv
3c3
< Source: `results/final/compare.json` and the raw answers in `results/final`. Lowest BF16 margin first, at most 8 per cell and 5 per condition. The margin is BF16's probability gap between its top two options at the first token; the pre-registered contrast C1 found flips concentrated in the lowest margin bin.
---
> Source: `../qflip_repro_out/compare.json` and the raw answers in `results/final`. Lowest BF16 margin first, at most 8 per cell and 5 per condition. The margin is BF16's probability gap between its top two options at the first token; the pre-registered contrast C1 found flips concentrated in the lowest margin bin.
2c2
<   "source": "results/final/compare.json",
---
>   "source": "../qflip_repro_out/compare.json",
3c3
<   "created": "2026-11-30T10:51:11-0800",
---
>   "created": "2026-12-16T00:52:00+0000",
5c5
<   "code_revision": "2f430eba5acfc136c915214fc4b1da553424f595",
---
>   "code_revision": "e4464c3ff7c7d48f874dbc023a686c61e686f344",
3c3
<   "created": "2026-11-30T10:51:11-0800",
---
>   "created": "2026-12-16T00:52:00+0000",
5c5
<   "code_revision": "2f430eba5acfc136c915214fc4b1da553424f595",
---
>   "code_revision": "e4464c3ff7c7d48f874dbc023a686c61e686f344",
2c2
<   "created": "2026-11-23T18:26:32+00:00",
---
>   "created": "2026-12-16T00:52:01+00:00",
25c25
< Source: `results/dev_vqa512/judge_calibration.json`. Verdict: **NOT ACCEPTED**; reasons: held-out recall on human-correct items 0.591 below 0.60.
---
> Source: `../qflip_repro_out/judge_calibration.json`. Verdict: **NOT ACCEPTED**; reasons: held-out recall on human-correct items 0.591 below 0.60.
```

`git status --short` printed nothing.

Against the document's table:

| File | Expected | Seen |
|---|---|---|
| `compare.json`, `pooled.json`, two stability summaries, `tables.md`, `fh_by_margin.svg`, `pairs_export.csv` | IDENTICAL | IDENTICAL, all seven |
| `failure_examples.md`, `failure_examples.json` | one difference each (source path) | as expected |
| `beneficial_rates.json`, `pairs_export.info.json` | three lines differ: `created`, `code_revision`, `code_dirty` | **two lines differ**: `created`, `code_revision`. `code_dirty` is `false` in both the committed and the regenerated file |
| `judge_calibration.json` | one line (`created`) | as expected |
| `vqa_tables.md` | one line (`Source:`) | as expected |
| `git status --short` | nothing | nothing |

### Step 8 (numbers by eye, in `../qflip_repro_out/tables.md`)

- T2: per-condition rows sum to 55 harmful (21+12+7+15), 21 beneficial (6+5+6+4), 55 neutral (12+15+14+14). The pooled accuracy 0.398 / 0.367 was seen in the step 6a `all` line, not in T2 (see section 4).
- T3, C1: 0.319 against 0.000, adjusted 99% interval `[+0.140, +0.512]`, marked `assessed *`. The other four family contrasts (C2, C4a, C4b, C4c) are marked `assessed` with adjusted intervals that include zero.
- T4, by margin: harmful flips 53, 2, 0.
- T6: peak memory 19400 and 10292 MiB; median latency 2.10 and 0.88 s.

## 4. What differed from the document, what was unclear, how long it took

Differences in results:

1. **`code_dirty` (step 7).** The document expects three differing lines in `beneficial_rates.json` and `pairs_export.info.json`. Only two differed; `code_dirty` is `false` on both sides. No numeric content differed.

Differences between the document's wording and the generated `tables.md` (step 8):

2. **T2 has no pooled row.** The generated T2 has four rows (Fog, LowLight, NoImage, clean). The pooled figures the document asks me to confirm "in T2, pooled row" are in the step 6a console output and in `REPORT.md`'s table, not in `tables.md`.
3. **T3 status words.** The document says "detected" and "not resolved"; `tables.md` says `assessed *` and `assessed`. `REPORT.md` uses "detected" / "not resolved". The numbers agree.

Side effects not mentioned in the document:

4. Step 4 (pytest) created three empty files in `manifests/`: `judge_label_sheet_2026-11-17.{akshay,bhagyesh,ronak}.csv.lock`. They are covered by `.gitignore` (`manifests/*.csv.lock`), so `git status --short` stays empty, and no tracked file changed. They were left in place.

Deviations on my side (environment, not the repository):

5. Ran in a Linux VM on the MacBook Pro, not in macOS itself.
6. Python 3.12.16 installed via `uv` because the VM only had 3.10.12; the document's own run used 3.12.3.
7. The clone directory was named `Quantization-fresh-clone-2026-12-15` instead of the default name.
8. The very first `git clone` failed because the sandbox could not delete git's lock files (`unable to unlink ... .git/config.lock: Operation not permitted`). After delete permission was granted for the Desktop folder, the incomplete folder was removed and the clone was repeated cleanly. Everything in this log is from that second, clean clone.
9. Step 3 failed once on the sandbox's network allowlist and passed on rerun (section 3).

`REPRODUCE.md` was not edited in this commit; items 1 to 4 are recorded here for the document's owner.

**Time:** about 20 minutes from clone (00:32 UTC) to the end of step 7 (00:52 UTC), most of it waiting for the network allowlist change between the two step 3 attempts. Steps 3 to 7 themselves ran in under one minute (00:51:18 to 00:52:01 UTC); step 2 was not timed.

## 5. What was reproduced

The analysis was reproduced from the recorded answers, judge replies, labels and profiling logs: every table file and the figure matched the committed files as the document specifies, except for the `code_dirty` line noted above; the model inference itself was not reproduced, and neither model was run.
