# Final report

`final/report.tex` builds `final/report.pdf` (ACM sigconf): `cd report/final && tectonic report.tex`, or
`bash leftover/60_rebuild_documents.sh` from the repo root, which regenerates the numbers first.

Nothing in `final/gen/` or `final/figs/` is edited by hand: `scripts/report_assets.py` writes both from the CSVs
under `results/`. The folder is self-contained, so it can be uploaded to Overleaf as it is.

- What each section says and where its numbers come from: `docs/REPORT_GUIDE.md`
- What is left to write: `leftover/README.md`, item 5
- The posters are in `poster/` and `poster_v2/` at the repo root; the slides in `presentation/`.
