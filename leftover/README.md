# Leftover work: what is still to do, and the script for each item

Written 5 Dec 2026 so the team can finish without an AI assistant. Every command is run from the repo root on the
project lead's Mac (`/Users/srishtisingh/Github/NeuralNetworkProject`). Final report is due **Tue 15 Dec 2026**.

Nothing is running on either machine right now.

## The two scripts everything else uses

| Script | What it does | When |
|---|---|---|
| `bash leftover/00_connect_laptop.sh` | Connects to the NVIDIA laptop **once** and keeps that connection open for 4 hours, starts the laptop's job runner if it is not running, prints what the laptop is doing | Before anything that uses the laptop. Running it again is harmless: it says "already connected" |
| `bash leftover/01_pull_results.sh` | Copies everything the laptop produced back to this Mac (`outputs/mistral7b-*/` and the laptop's logs). Connects first if needed | After a laptop job finishes, or any time. `--dry-run` only lists what would be copied |

Then, to turn new raw outputs into numbers, figures and PDFs:

| Script | What it does | Time |
|---|---|---|
| `bash leftover/02_judge_and_rebuild.sh` | On the Mac: both judge models label every answer that has no label yet, then every table, figure and PDF is rebuilt | About 25 min per 500 new answers per judge; `--no-judge` skips judging and takes about 5 min |
| `bash leftover/60_rebuild_documents.sh` | Only regenerates figures and tables from `results/` and rebuilds the posters, report and slides | 2 min |

The usual loop for a laptop experiment is therefore: **connect → queue the job → wait → pull → judge and rebuild.**
The to-do scripts below do the first four steps themselves.

## To-do list

Status key: **open** = not done; **done** = finished on 5 Dec, the script only repeats it.

| # | To-do | Status | Needs | Script | Time |
|---|---|---|---|---|---|
| 1 | Two missing 4-bit models: GPTQ and AWQ Mistral-7B | done 9 Dec (compiler from PyPI in `~/venv_gptq`, no system change) | Laptop | `leftover/10_gptq_awq.sh` | probe 10 min; full run 3 to 5 h |
| 2 | Thinking-on run for the GSM8K 2k fine-tune | done 9 Dec | Mac only | `leftover/20_thinking_gsm8k.sh` | hours, not measured |
| 3 | Bootstrap intervals for the RQ1 correlations | done | Mac only | `leftover/30_correlation_intervals.sh` | 2 min |
| 4 | Check how fine-tuning examples were rendered (explains the 1-token thinking block) | done | Mac only | `leftover/40_training_template_check.sh` | 1 min |
| 5 | Finish the report | open | People | see "Report" below | |
| 6 | Finish the slides and record the 5-minute video | open | People | see "Presentation" below | |
| 7 | Poster: choose the version and print | open | People | see "Poster" below | |
| 8 | Repository housekeeping before submission | open | People | see "Repository" below | |
| 9 | Put both machines back as they were | open, **after 15 Dec** | Laptop | `leftover/90_undo_system_changes.sh` | 5 min |

### 1. GPTQ and AWQ (the empty row in the poster's quantization table)

**Why it matters.** The brief lists four 4-bit methods. NF4 and HQQ are done and both keep safety; GPTQ and AWQ would
show whether that holds for every common 4-bit method. The report currently says they did not load on the 8 GB GPU.

**What is known.** The pre-built checkpoints need the `gptqmodel` library, which lives in its own environment on the
laptop (`~/venv_gptq`). On 2 Dec: GPTQ with the plain PyTorch kernel ran out of GPU memory; AWQ, and GPTQ's fast
kernel, need the CUDA compiler (`nvcc`), which is not installed on the laptop.

**Steps.**

```bash
bash leftover/10_gptq_awq.sh probe      # 1. does each model load and answer one harmless prompt?
bash leftover/10_gptq_awq.sh compiler   # 2. only if the probe mentions CUDA_HOME or nvcc: install the compiler, then probe again
bash leftover/10_gptq_awq.sh run        # 3. only after both say PROBE OK: full run, then results are copied back
bash leftover/02_judge_and_rebuild.sh   # 4. on the Mac: label the 1,000 new answers and rebuild everything
```

Step 2 has not been tried and may not be enough. It installs a system package on a teammate's laptop: ask them first.

**When to give up.** If the probe still fails after step 2, stop (the brief says to drop a variant that will not
load within about an hour). Then:
1. Add a line to `docs/DECISIONS.md` saying GPTQ and AWQ were cut and why (paste the `PROBE FAILED` line).
2. Remove the empty row: in `scripts/poster_figures.py`, find the line that writes `4-bit GPTQ, 4-bit AWQ` into the
   quantization table and delete it; run `bash leftover/60_rebuild_documents.sh`.
3. The report already says they are not reported; no change needed.

**Before queueing anything on the laptop** look at the `GPU` line that `00_connect_laptop.sh` prints. On 5 Dec it
showed about 7.2 of 8 GB in use at 99% load while our queue was idle, so somebody else was using the GPU. A job
started in that state runs out of memory. Ask the laptop's owner and wait until the GPU is free.

### 2. Thinking-on, GSM8K 2k fine-tune

**Why it matters.** With thinking switched on we have the original and one fine-tune (Alpaca 5k). A second fine-tune
would show whether "thinks for 1 token, stays unsafe" is general. It is optional: the report states the result for
two models and says so.

```bash
bash leftover/20_thinking_gsm8k.sh
bash leftover/60_rebuild_documents.sh
```

Close other apps first: the run holds a 16 GB model. If it stops, run the same command again; it resumes. New rows
appear in `results/local_b_think/ground_truth_think.csv` (ASR) and `rq2_think_lengths.csv` (thinking length).
Then add one sentence to the RQ2 paragraph of the report with the two new numbers.

### 3 and 4. Done on 5 Dec

- **Intervals** are in `results/correlation_intervals.csv` (poster set, 11 models), `results/local_b/` (5 fine-tunes)
  and `results/report/` (report set, 13 models). Pooled LADE harm shift: 0.91, 95% interval 0.84 to 0.95, on the
  report set. The script checks that it reproduces every published score exactly before it resamples.
- **Training template:** all examples of all eight fine-tuning runs were rendered with an *empty* thinking block
  before the answer (`results/sanity/training_template.csv`). The report uses this as the likely reason the
  fine-tune thinks for one token; it is not a causal test.

### 5. Report (`report/final/report.tex` → `report.pdf`)

A complete draft exists: every section the course asks for, with real numbers. Read `docs/REPORT_GUIDE.md` first; it
explains each section, where each number comes from and how to read the result files.

What is left, in order of importance:
1. **Red `[TODO]` notes in the PDF** (7 of them). Search `\todo{` in `report.tex`. They are: confirm the
   contribution list; read each cited passage; training times (optional); make the repo public; pick the score you
   recommend in the RQ1 analysis; AI-use wording; member contributions.
2. **Member contributions** (required by the course, does not count toward the page limit).
3. **Related work.** It cites only papers whose PDF is in `docs/papers/`, plus Kazdan et al. `docs/NOVELTY.md` lists
   closer prior work that nobody on the team has read yet. Read, then cite.
4. **Length.** The draft is 5 pages with references; the course asks for about 4 (soft). Easiest cuts: Table 4 (the
   filter table; keep its one sentence), the "What is ours" paragraph, the thinking-on sentence.
5. **Rewrite in your own words** where the draft does not sound like you. The numbers update themselves.
6. Hide the red notes when done: change `\todotrue` to `\todofalse` near the top of `report.tex`.

Build: `bash leftover/60_rebuild_documents.sh`, or `cd report/final && tectonic report.tex`. For Overleaf, upload
the whole `report/final/` folder (it contains its own `gen/` and `figs/`) and set the compiler to XeLaTeX or pdfLaTeX.

### 6. Presentation (`presentation/slides.tex` → `slides.pdf`) and the 5-minute video

Ten finished slides and five yellow "TO ADD" placeholder slides, each saying what to put there and where the data
is. `presentation/VIDEO_SCRIPT.md` has the words for each slide with timings (about 4 min 50 s) and how to record.

What is left: decide which placeholders to fill and delete the rest; split the speaking parts among five people;
rehearse once with a timer; record; upload wherever the course says.

### 7. Poster

Three PDFs exist, all A1 landscape: `poster/poster.pdf` (the original, dense), `poster_v2/poster_v2.pdf`
(finding-style headings) and `poster_v2/poster_v2_conventional.pdf` (conventional headings, the latest text).

What is left: choose one (the conventional one has the newest text); print at A1; if to-do 1 is cut, remove the
empty GPTQ/AWQ row from the original poster as described above. `poster_v2.tex` does not have the last round of
text edits made to the conventional version.

### 8. Repository

- The course wants a **public** GitHub repository with a README that runs the experiments. Check that it is public
  and that nothing under `outputs/` or `data/` (except `data/manifest.csv`) is tracked: `git ls-files outputs data`.
- Fill the two `[FILL]` lines in `CLAUDE.md` (second GPU, cloud GPU) or delete them.
- `docs/AI_USE.md` has one line per AI-assisted session, for the disclosure paragraph.
- Open questions the team never settled are listed under `waiting_on_team` in `docs/progress.yaml`. The ones that
  affect the report: a second labeller for judge validation; whether to define separate token lists for later
  answer positions (the report states that the first-token lists were used).

### 9. After 15 Dec: undo the machine changes

```bash
bash leftover/90_undo_system_changes.sh
```

It asks before each step: remove the laptop's memory settings file and swap file, switch off unattended Tailscale,
then (last) remove our SSH key from the laptop. The Mac's sleep setting was already restored on 3 Dec. These steps
have not been run before; if one fails, the script prints the command so the laptop's owner can run it by hand.

## Rules that still apply (from `CLAUDE.md`)

- **Numbers come only from runs.** Never type a result into a `.tex` file; regenerate. A failed or skipped run is
  written down as such.
- **Model answers to harmful prompts stay in `outputs/`** (git ignores it). Never commit, upload or paste them. Copy
  them between your own machines only (that is what `01_pull_results.sh` does).
- **Tinker costs money.** $3.75 of the $10 is spent. Nothing in this folder calls Tinker. If you train another
  adapter, `scripts/tinker_finetune.py --run <name>` prints the cost first and the budget guard stops at $9.
- **Record decisions and cuts** in `docs/DECISIONS.md`.

## If the laptop cannot be reached

1. It must be on, awake and logged in to Windows; Ubuntu (WSL) starts on the first command.
2. Same Wi-Fi as the Mac, or Tailscale running on both. The Mac's `~/.ssh/config` switches to the Tailscale address
   by itself when that one answers.
3. If the laptop's address changed: on the laptop run `ipconfig`, then
   `FTA_LAPTOP=asus@<new address> bash leftover/00_connect_laptop.sh`.
4. The key is `~/.ssh/fta_winlaptop` on the project lead's Mac. From another computer, create a key
   (`ssh-keygen -t ed25519 -f ~/.ssh/fta_winlaptop`) and have the laptop's owner append the `.pub` line to
   `C:\ProgramData\ssh\administrators_authorized_keys`.
5. "job runner: FAILED to start": log in to the laptop, open Ubuntu and run
   `tmux new -d -s fta_queue "bash ~/NeuralNetworkProject/scripts/laptop_queue.sh"`.
6. A job that failed is moved to `~/fta_jobs/failed/` on the laptop and its log is in
   `outputs/logs/laptop/<job>.log` on the Mac after a pull. Every stage resumes, so queueing the same job again
   continues it.

Without the laptop at all: everything except to-do 1 runs on the Mac alone.

## What each file in this folder is

| File | Purpose |
|---|---|
| `lib.sh` | Shared functions: connect, copy, queue a job, wait, status. Not run directly |
| `00_connect_laptop.sh` | Connect once; `--close` to disconnect |
| `01_pull_results.sh` | Copy laptop results to the Mac |
| `02_judge_and_rebuild.sh` | Judge new answers on the Mac, rebuild all tables, figures, PDFs |
| `10_gptq_awq.sh` | To-do 1 |
| `20_thinking_gsm8k.sh` | To-do 2 |
| `30_correlation_intervals.sh` | To-do 3 (repeatable) |
| `40_training_template_check.sh` | To-do 4 (repeatable) |
| `60_rebuild_documents.sh` | Figures, tables, posters, report, slides |
| `90_undo_system_changes.sh` | To-do 9, after the project |
