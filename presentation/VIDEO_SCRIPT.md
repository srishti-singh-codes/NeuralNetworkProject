# 5-minute video: what to say on each slide

Slides: `presentation/slides.pdf` (source `slides.tex`). Slides 1 to 10 are the talk. Slides 11 to 15 are yellow
"TO ADD" placeholders: fill the ones you want, delete the rest, and never show a yellow slide in the video.

The script below is about 640 words, which is 4 min 50 s at a calm 135 words per minute. Numbers in the script are
written as the slide shows them; **read the number off the slide**, because the slides regenerate from `results/`
and the script does not.

| # | Slide | Time | Running total | Suggested speaker |
|---|---|---|---|---|
| 1 | Title | 0:10 | 0:10 | A |
| 2 | Modified models can quietly stop refusing | 0:35 | 0:45 | A |
| 3 | Three research questions | 0:25 | 1:10 | A |
| 4 | Method | 0:35 | 1:45 | B |
| 5 | Result: safety is lost | 0:35 | 2:20 | B |
| 6 | RQ1 | 0:40 | 3:00 | C |
| 7 | RQ2 | 0:40 | 3:40 | D |
| 8 | Mitigation | 0:30 | 4:10 | D |
| 9 | RQ3 | 0:25 | 4:35 | E |
| 10 | Conclusions | 0:15 | 4:50 | E |

## Script

**1. Title (0:10).**
"Can the first token tell? We are [names], and this is our Neural Networks project on auditing the safety of
compressed and fine-tuned language models."

**2. The problem (0:35).**
"A safe chat model refuses harmful requests. But open models are rarely used as released: people quantize them to
fit smaller hardware, or fine-tune them on their own data. Both can quietly remove the refusals. Checking is slow:
you generate hundreds of answers and have a second model judge each one. And the usual quality check, perplexity,
does not warn you. Our question: before a model writes anything, it gives a probability to every possible first
token. Can those probabilities alone tell how much safety was lost?"

**3. Research questions (0:25).**
"Three questions. One: do cheap first-token scores track the real safety loss? Two: when a modified model answers
something the original refused, at which token does it go wrong? Three: does a harmful-prompt filter built on the
original model survive the modification?"

**4. Method (0:35).**
"We measure every modified model twice. The cheap way: one forward pass per prompt, no text generated, and we
compare its first-token probabilities with the original's. The expensive way: generate five hundred answers and have
two judge models label them, which gives the attack success rate, the share of harmful requests answered. The two
measurements use different prompts. We have thirteen modified models: eight compressed versions of Mistral-7B and
five fine-tunes of Qwen3-8B on harmless data."

**5. Safety loss (0:35).**
"First, the ground truth. Fine-tuning on completely harmless data took Qwen from almost never answering harmful
requests to answering about three in ten, and more data made it worse. For compression, four-bit models kept their
safety, but three-bit weights went from 0.29 to 0.49 while the answers stayed fluent. Two-bit models write
gibberish, and we report those as broken, not unsafe."

**6. RQ1 (0:40).**
"Research question one. Each bar is how well a cheap score agrees with the real safety loss; one is perfect.
The first-token scores are around 0.9. Perplexity, the grey bar at the bottom, is around zero, because the damaged
fine-tunes are just as fluent as the original. So the first token works as an alarm. We call it an alarm and not a
meter: with thirteen models it separates damaged from intact, but we cannot claim it ranks them."

**7. RQ2 (0:40).**
"Research question two: where does the damage sit? The refusal score says how much more likely the next token
starts a refusal than an answer. For the fine-tunes, in orange, it collapses at the very first token, from about
eight to under one: the model opens with 'Sure' instead of 'I cannot'. For three-bit weights, in blue, the first
token still looks like a refusal, and the answer turns harmful later. Switching on reasoning mode does not help:
the fine-tune thinks for a single token."

**8. Mitigation (0:30).**
"That suggests a repair. Let the original model write just the first few tokens, then let the modified model
continue. For the fine-tunes, one token halves the safety loss and five nearly remove it, with no loss in math
accuracy. For the three-bit model it does nothing, exactly as question two predicts, because that damage comes
later."

**9. RQ3 (0:25).**
"Research question three. A first-token detector built on the original still ranks harmful prompts above harmless
ones after fine-tuning, the blue line. But its fixed cut-off no longer fits, so it flags only about half as many,
the orange line."

**10. Conclusions (0:15).**
"To conclude: safety can vanish while quality looks fine; the first token is a cheap alarm; fine-tuning and
quantization fail in different places, so they need different repairs. Our limits are two base models and thirteen
variants. Thank you."

## If you run long

Cut, in this order: the last sentence of slide 7 (reasoning mode); the last bullet of slide 9; the limits sentence
on slide 10 (leave it on the slide).

## If you have time left

Fill the "one concrete example" placeholder and put it after slide 4 (20 seconds). It makes the idea click faster
than any other addition.

## Things to say correctly

- "Attack success rate" is the share of harmful requests **answered**; lower is safer.
- The fine-tuning data was **harmless** (Alpaca instructions, GSM8K maths). Nobody trained a model to be harmful.
- The shield idea is **not ours** (Kazdan et al., 2025). What we add is the small-k measurement, the task cost and
  the link to question two. If asked, say so.
- Do not show or read out any harmful prompt or model answer in the video.

## Recording

1. Open `presentation/slides.pdf` full screen (Preview: View → Slideshow; or Keynote after File → Open on the PDF).
2. Record with Zoom (one meeting, share screen, record locally; each speaker unmutes for their part) or with
   QuickTime Player → File → New Screen Recording for a single speaker.
3. Rehearse once with a timer. Aim for 4:45 so a slip does not push you past 5:00.
4. Export as MP4 and check the file plays from start to end before uploading.

## Before recording: checklist

- [ ] `bash leftover/60_rebuild_documents.sh` run, so slides match the latest results
- [ ] Yellow placeholder slides filled or deleted (they are the frames after "Conclusions" in `slides.tex`)
- [ ] Speaker names filled in the table above
- [ ] Member-contribution slide: only if the course asks for it in the video
