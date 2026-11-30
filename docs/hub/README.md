# Team hub source

`first-token-hub.html` is the source of the team hub, published as a Claude artifact at
https://claude.ai/artifact/7uzRm9kAcqhAeGJBPTHvkD (private until shared from its Share menu). It shows six views (Method comes from `method.html` in this folder, Data from `docs/DATA.md`, Sample size from `stage/sample_size.json`): Progress
(from `stage/progress.json`), Results (from `stage/results.json`, built from `docs/results_plan.yaml` and run outputs)
and Guide (from `docs/EXPLAINER.md`).

To refresh it: `uv run python scripts/progress.py`, then republish this page to the same artifact with
`stage/progress.json`, `stage/results.json`, `stage/sample_size.json`, `stage/method.html`, `stage/DATA.md` and `stage/EXPLAINER.md` attached under those names. The `stage/` folder
is git-ignored. The page does not update by itself between publishes.
