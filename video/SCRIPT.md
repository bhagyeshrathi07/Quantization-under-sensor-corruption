# Demo video transcript

Video: [How Quantization Hides Driving Accuracy Failures](https://www.loom.com/share/e1b47e180add40ff801b4cf0a20f3212).

Duration reported by Loom: **118.403 seconds (1:58.403)**, below the 2:00 limit.

This is Loom’s automatic transcript of the uploaded recording, not the rehearsal script. It has not been independently verified against the audio. Wording, repetitions, and numerical approximations are retained as transcribed. Timestamps mark the start of each transcript segment.

## 00:00.011

Alright, so this is our project which studied what model compression hides behind average accuracy in driving questions. So, 4-bit quantization reduces memory and speeds up responses.

## 00:10.587

We asked what happens to an individual answer. So, here the benchmark says that the car is going straight at a slow speed.

## 00:16.891

The original model answered correctly, however, its compressed version answered incorrectly and said it was steering left. So, therefore, we used DriveBench, which is test-driving understanding.

## 00:26.044

We measured accuracy, then tracked exactly which answers changed. Now, previous work emphasized average scores. We added paired decision-level comparisons, and we wanted to know when the original is right, how often does compression actually make it wrong?

## 00:40.501

So, we tested both models on identical outputs, 266 multiple-choice questions across 4 conditions, producing a little over 1,000 pairs. pairs from 116 scenes.

## 00:50.160

Accuracy fell a little bit, um, and compression lost 55 originally correct answers, while correcting 21 others. Now, on clean images, compression lost 15 of 47 correct answers, with low margins, versus 0 of 59 with higher margins.

## 01:06.921

So, this motivates testing confidence-based abstention. We did not establish a deployment plan. Another example shows the original barely choosing it correctly, while compression switches to a completely wrong answer.

## 01:19.883

Peak memory fell almost 50%, and median responses were almost 2.5 times faster, so our quality tolerance was missed. Now, removing images improved perception accuracy, but reduced behavior accuracy.

## 01:30.797

So, accuracy alone cannot establish that a model uses images. Now, only the margin comparison was resolved. Task, fog, darkness, and missing image effects remained uncertain.

## 01:40.723

The judge recognized only 13 of 22 human correct answers missing our requirement. Therefore, the short answer questions remained unscored. Now, the takeaway here is that we have to evaluate compressed models decision by decision, starting where the original was unsure, and these are just benchmark findings

## 01:56.150

and not demonstrated driving safety. Thank you.
