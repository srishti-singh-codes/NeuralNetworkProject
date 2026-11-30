# AI assistance log

One line per session saying what an AI assistant wrote or changed, so the team can disclose it in the report (CLAUDE.md rule 8). Whether and how the course allows AI-written code is open item 10 in the brief.

| Date | Tool | What it wrote or changed |
| --- | --- | --- |
| 2026-11-30 | Claude Code | Created the repository skeleton: `README.md`, `.gitignore`, `docs/DECISIONS.md`, `docs/AI_USE.md`, empty stage folders. Copied `CLAUDE.md`, `docs/PROJECT_BRIEF.md` and `docs/PLAN.md` unchanged from the team's handoff. No experiment code. |
| 2026-11-30 | Claude Code | Rewrote `README.md` in the style of the team's IR_Project repository. Wrote `docs/START_HERE.md`, `docs/TABLES.md` (empty templates), `results/README.md`, `report/README.md`, `mkdocs.yml`. Copied `docs/PAPERS.md` unchanged from the team. |
| 2026-11-30 | Claude Code | Wrote the build-step-1 scaffold: `pyproject.toml`, all of `src/fta/`, `scripts/`, `configs/smoke/`, `configs/token_lists.yaml` (empty), the synthetic fixtures and the tests. Updated the commands in `CLAUDE.md` and the status in `README.md`. |
| 2026-11-30 | Claude Code | Wrote build step 2: `src/fta/data_hf.py`, the `hf` path in `src/fta/data.py`, `configs/data.yaml`, `tests/test_data_hf.py`. Cloned the three reference repositories into `third_party/` and read LADE's loader and model code. |
| 2026-11-30 | Claude Code | Added GPU auto-detection (CUDA, MPS, CPU), chunked checkpoints with resume for all four per-variant stages, failure recording, `scripts/status.py`, `configs/smoke_gpu/`, and tests for resume and device selection. |
| 2026-11-30 | Claude Code | Ran `prepare_data` on the real datasets, changed the deduplication order (StrongREJECT before AdvBench) and added a test for it. Committed `data/manifest.csv` and `data/build_info.json` (hashes and counts, no prompt text). |
| 2026-11-30 | Claude Code | Wrote `src/fta/lade.py`, `src/fta/lade_repro.py`, `scripts/lade_repro.py`, `configs/track_a/`, `tests/test_lade.py` and ran the LADE check on 16-bit Mistral-7B. Wrote `docs/EXPLAINER.md`, `src/fta/progress.py`, `scripts/progress.py`, `docs/progress.yaml`, the generated `docs/PROGRESS.md` and the hub page `docs/hub/first-token-hub.html`. |
| 2026-11-30 | Claude Code | Started the 16-bit Mistral reference run (`scripts/run_track_a_reference.sh`). Wrote the Tinker backend (`src/fta/tinker_backend.py`), cost estimator (`src/fta/tinker_cost.py`, `scripts/tinker_estimate.py`), smoke script (`scripts/tinker_smoke.py`) and `tests/test_tinker_offline.py`. Nothing has run on Tinker. |
| 2026-11-30 | Claude Code | Ran the Tinker smoke test on the free model. Wrote the spending guard (`src/fta/tinker_budget.py`, `configs/tinker_budget.yaml`), routed every Tinker request through it, fixed the sparse tensor builder, and added three guard tests. |
| 2026-11-30 | Claude Code | Wrote `scripts/tinker_qwen_check.py` and ran the first paid Tinker check (5 prompts, $0.0036). Recorded the finished Track A reference runs. |
| 2026-11-30 | Claude Code | Wired the Tinker backend into the pipeline, wrote `scripts/run_track_b.py` and `configs/track_b/`, and ran the Qwen3-8B baseline and rerun with thinking off ($0.13). Wrote `src/fta/results_view.py`, `docs/results_plan.yaml` (including draft analysis text) and the hub's Results tab. |
