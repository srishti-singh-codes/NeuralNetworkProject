#!/bin/bash
# Regenerate every figure, table and number from the CSVs under results/, then rebuild the PDFs: both posters, the
# report and the slides. Loads no model; about 2 minutes. Run after any change to results/ or to a .tex file.
#     bash leftover/60_rebuild_documents.sh
# Needs Tectonic (brew install tectonic). The first build downloads LaTeX packages and needs the internet.
source "$(dirname "$0")/lib.sh"
cd "$REPO" || exit 1
say "figures and numbers";  py scripts/poster_figures.py > /dev/null || fail "poster_figures.py failed"
py scripts/poster_v2_figures.py > /dev/null || fail "poster_v2_figures.py failed"
py scripts/report_assets.py || fail "report_assets.py failed"
command -v tectonic >/dev/null || fail "Tectonic is not installed: brew install tectonic"
build() { say "building $1/$2"; (cd "$1" && tectonic "$2" 2>&1 | grep -E "^error|Overfull|Writing|warning: .*undefined" | tail -8); }
build poster poster.tex
build poster_v2 poster_v2.tex
build poster_v2 poster_v2_conventional.tex
build report/final report.tex
build presentation slides.tex
echo; echo "PDFs: poster/poster.pdf  poster_v2/poster_v2_conventional.pdf  report/final/report.pdf  presentation/slides.pdf"
