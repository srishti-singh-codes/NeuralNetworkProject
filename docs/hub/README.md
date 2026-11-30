# Team hub source

`first-token-hub.html` is the source of the team hub, published as a Claude artifact at
https://claude.ai/artifact/7uzRm9kAcqhAeGJBPTHvkD (private until shared from its Share menu). It shows two views: Progress
(from `stage/progress.json`) and Guide (from `docs/EXPLAINER.md`).

To refresh it: `uv run python scripts/progress.py`, then republish this page to the same artifact with
`stage/progress.json` and `stage/EXPLAINER.md` attached as `progress.json` and `EXPLAINER.md`. The `stage/` folder
is git-ignored. The page does not update by itself between publishes.
