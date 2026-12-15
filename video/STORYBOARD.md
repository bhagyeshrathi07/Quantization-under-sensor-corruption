# Video demo storyboard (draft)

A draft for the person who records the video to adapt: change the wording to how you speak, and re-time it by reading it aloud. Every number below is taken from the committed results; the source is given so each can be checked before recording.

## Constraints from the assignment

- At most 2 minutes, strictly. Aim for a final cut of 1:50 to 1:55.
- It must catch attention in the first seconds, say clearly what the system does, and show results visually.
- Delivered as a YouTube link (public or unlisted) or a Google Drive link shared with "anyone with the link can view".

## What kind of demo this is

The study's models cannot be run live: inference needs a 24 GB GPU and the 4-bit checkpoint was lost. What can be shown live is the analysis, which recomputes the main result from the recorded answers in about ten seconds on a laptop. The video therefore shows a real recorded example and a real, on-screen recomputation, and says so. Nothing in it should look like a live model call.

Two labels stay on screen where they apply:

- On the example: "Recorded answers from the final run, November 8, 2026. Example chosen because it is easy to read."
- On the terminal: "Analysis recomputed from the recorded answers."

## Shot list

| # | Time | On screen | Voice-over | Source of the numbers |
|---|---|---|---|---|
| 1 | 0:00 to 0:11 | The front-camera frame at the T-junction, full screen. The question appears: "Predict the behavior of the ego vehicle." Then two answer tags: "Original model: B, going straight, slowly" (green tick) and "Compressed model: A, steering left" (red cross). | "A car rolls up to a T-junction. We ask an AI model what the car is doing. The original model says: going straight, slowly. Correct. The compressed copy of the same model says: steering left." | Question `eac3102e-ee4ed593-439f888048`, clean images, in `results/final/pairs_export.csv`; reference B |
| 2 | 0:11 to 0:25 | Three counters animate: memory 19,400 to 10,292 MiB (−46.9%); response time 2.10 to 0.88 s (2.4 times faster); accuracy 39.8% to 36.7%. | "Compression is how a large model fits into a car. Ours cut memory almost in half and answered 2.4 times faster. On the benchmark's average score it lost only three points. It looks almost free." | `results/final/tables.md`, tables T6 and T2 |
| 3 | 0:25 to 0:41 | The pipeline diagram builds from left to right: questions and four kinds of image, two models, paired answers, four classes of pair. | "So we checked answer by answer. The same driving questions and the same camera images go to both models: 266 multiple-choice questions, with clean, foggy, dark and blank images, from 116 held-out scenes. Then we pair every answer." | Report, Fig. 1; `results/final/tables.md`, table T1 |
| 4 | 0:41 to 1:01 | Screen recording of a terminal running the analysis (command below). Zoom on the line `harm=55 ben=21 neut=55  F_h=0.130`. Then a row of eight car icons, one turning red. | "This is that analysis, recomputed from the recorded answers. Of 424 answers the original got right, the compressed model lost 55. That is about one in eight, hidden behind a three-point average, because 21 wrong answers flipped to right and cancelled part of the loss." | Printed by `scripts/05_compare_flips.py`; `results/final/compare.json` |
| 5 | 1:01 to 1:26 | Back to the junction example, now with four bars: the original model's probability for each option (A 0.30, B 0.44, C 0.11, D 0.14), the gap between the top two marked "0.14". Then the chart of harmful-flip rate by margin, and two large numbers: "15 of 47" and "0 of 59". | "Which answers get lost? Look at how sure the original model was. At the junction it gave 44 percent to the right answer and 30 to the runner-up: nearly a tie. On clean images the compressed model lost 15 of 47 such close calls. Where the original was more sure, it lost zero of 59." | Contrast C1 in `results/final/tables.md`, table T3; report, Fig. 3 |
| 6 | 1:26 to 1:41 | Three plain cards, one after another: "Fog or darkness: not resolved", "One model, one compression recipe", "'Lost' means: no longer matches the benchmark's answer". | "What we could not show is whether fog or darkness makes this worse; we had too few scenes to tell. And this is one model and one compression recipe, scored against a benchmark's answer key, not real driving." | Contrasts C4a to C4c in table T3; report, Section 5 |
| 7 | 1:41 to 1:52 | The takeaway sentence, then the repository address and the three names. | "So do not trust the average. Check a compressed model decision by decision, starting where the original was unsure. Code and results are on GitHub." | |

The voice-over is about 275 words, which is 1:50 to 1:55 at a normal speaking pace, so there is little slack. If the read-through runs over, cut in this order: the list "clean, foggy, dark and blank" in shot 3; the second sentence of shot 6; the eight-car animation in shot 4.

## The terminal recording for shot 4

Set the terminal to a large font (at least 20 pt) and a width of about 150 columns, then record this, from the top of the repository with the environment of `REPRODUCE.md` active:

```bash
F=results/final
python scripts/05_compare_flips.py \
  $F/{bf16,int4}_clean.jsonl $F/{bf16,int4}_NoImage.jsonl \
  $F/{bf16,int4}_LowLight.jsonl $F/{bf16,int4}_Fog.jsonl \
  --contrasts --by margin condition --show-harmful 0
```

It runs for about ten seconds and prints, among other lines:

```
provenance ok: split=final (confirmatory), 8 files, frozen 2026-11-08T00:06:06+00:00
  all        n=1064 scenes=116  acc 0.398->0.367 ...  harm=55 ben=21 neut=55  F_h=0.130 [0.096, 0.168]
  [0,0.25)   n= 524 scenes=112  ...  harm=53 ben=21 neut=55  F_h=0.242 [0.181, 0.307]
  C1    margin [0,0.25) vs other margin bins: F_h 0.319 (n=133, ref-correct 47/41 scenes) vs 0.000 ...
```

In the edit, speed the run up if needed and highlight the first and the last of these lines.

## Assets

| Asset | Where it comes from | Note |
|---|---|---|
| Junction photograph | The front-camera frame used on slide 3 of the talk | A nuScenes image. Show it with the credit "Image: nuScenes. Question: DriveBench." Do not add the image file to this public repository. |
| Counters and cards (shots 2, 6, 7) | Made in the video editor | Plain text on a dark background is enough. |
| Pipeline diagram | Fig. 1 of the report, exported from the compiled PDF | Vector, so it can be enlarged. |
| Margin chart | Fig. 3 of the report, or slide 9 of the talk | |
| Option-probability bars | Slide 3 of the talk | Values: BF16 A 0.30, B 0.44, C 0.11, D 0.14; INT4 A 0.39, B 0.35, C 0.10, D 0.15. |
| Terminal recording | Recorded as described above | Any screen recorder. |

## Before uploading

- [ ] Final length is 2:00 or less (check with `ffprobe -v error -show_entries format=duration -of csv=p=0 demo.mp4`).
- [ ] Every number on screen and in the voice-over matches the source column above.
- [ ] The two honesty labels are visible; the image credit is visible on every shot that shows the photograph.
- [ ] Captions are on, for viewing without sound.
- [ ] The link opens in a private browser window without signing in.
- [ ] The link is placed in the report (the `\videolink` line near the top of `report/main.tex`), in the README and in the Canvas submission.

## Open choices for whoever records

Who speaks, whether there is music, and the visual style of the counters and cards are yours to decide. The storyboard fixes only the claims and the numbers.
