# Build the paper. Run from this directory (paper/), e.g.
#
#   make pdf          compile build/main.pdf with tectonic (BibTeX runs automatically)
#   make supplement   compile build/supplement.pdf (Supporting Information S1-S5)
#   make check        pdf and supplement, then fail on undefined references or citations, multiply
#                     defined labels, overfull lines wider than 2 pt, and on claim ids that are
#                     missing from data/claims.json; do-not-quote tags are listed for review, not
#                     rejected
#   make submission-check  check, then fail while any "% FLAG:" line (an item the author must
#                     supply before submission) remains in the sources
#   make claims       list every ledger claim id tagged in sections/*.tex and supplement.tex
#   make figures      regenerate the data figures and figures/FIGURE_SOURCES.md from data/
#   make clean        remove build/ (the figure virtual environment included)
#
# Everything this Makefile creates goes under BUILD (default build/, git-ignored).
# Nothing here measures anything: the figures are plots of the 2025 records in data/tidy.

SHELL      := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

TECTONIC   ?= tectonic
PYTHON     ?= python3
BUILD      ?= build
FIG_VENV   := $(BUILD)/venv-figures

SECTIONS   := $(sort $(wildcard sections/*.tex))
FIG_PDFS   := figures/timeline.pdf figures/context.pdf figures/crossover.pdf \
              figures/palettization.pdf figures/shapes.pdf figures/limits.pdf
SOURCES    := main.tex $(SECTIONS) references.bib figures/architecture.tex $(FIG_PDFS)

.PHONY: all pdf supplement check submission-check claims figures clean help

all: pdf

help:
	@sed -n '1,17p' Makefile

pdf: $(BUILD)/main.pdf

$(BUILD)/main.pdf: $(SOURCES)
	@mkdir -p "$(BUILD)"
	"$(TECTONIC)" -X compile --keep-logs --keep-intermediates -o "$(BUILD)" main.tex

supplement: $(BUILD)/supplement.pdf

$(BUILD)/supplement.pdf: supplement.tex references.bib
	@mkdir -p "$(BUILD)"
	"$(TECTONIC)" -X compile --keep-logs --keep-intermediates -o "$(BUILD)" supplement.tex

# The claim check: every "% claim: <id>" comment in sections/*.tex must name a claim of
# ../data/claims.json. Do-not-quote claims may be tagged only where the text reports them as a
# conflict or an absence; those tags are listed (with file and line) for review, not rejected.
define CLAIMS_PY
import json, re, glob, sys
claims = json.load(open("../data/claims.json"))
claims = claims["claims"] if isinstance(claims, dict) else claims
status = {c["id"]: c["status"] for c in claims}
used, missing = {}, []
for path in sorted(glob.glob("sections/*.tex")) + ["supplement.tex"]:
    for n, line in enumerate(open(path, encoding="utf-8"), 1):
        m = re.search(r"%\s*claim:\s*(.*)", line)
        if not m:
            continue
        for part in re.split(r"[,;]", m.group(1)):
            key = part.strip().split(" ")[0] if part.strip() else ""
            if not key or key.startswith("source"):
                continue
            where = f"{path}:{n}"
            if key not in status:
                missing.append(f"{key} ({where})")
            used.setdefault(key, []).append(where)
for key in sorted(used):
    print(f"{key:48s} {status.get(key, 'MISSING'):22s} {len(used[key])}x")
dnq = sorted(k for k in used if status.get(k) == "do-not-quote")
print(f"\n{len(used)} of {len(status)} claims tagged; do-not-quote tags to review: {len(dnq)}")
for k in dnq:
    print(f"  {k}: {', '.join(used[k])}")
if missing:
    sys.exit("claim ids not in data/claims.json: " + ", ".join(missing))
endef
export CLAIMS_PY

claims:
	@"$(PYTHON)" -c "$$CLAIMS_PY"

check: pdf supplement claims
	@status=0; for log in "$(BUILD)/main.log" "$(BUILD)/supplement.log"; do \
	if grep -E "undefined (references|citations)|Reference .* undefined|Citation .* undefined" "$$log"; then status=1; fi; \
	if grep -E "multiply defined|multiply-defined" "$$log"; then status=1; fi; \
	if grep -E "Overfull \\\\hbox \(([2-9]|[1-9][0-9]+)\.[0-9]+pt too wide\)" "$$log"; then status=1; fi; \
	if grep -E "^! " "$$log"; then status=1; fi; \
	if grep -E "Float too large" "$$log"; then status=1; fi; \
	done; \
	if [ $$status -eq 0 ]; then echo "check: no undefined or multiply defined labels, no overfull line > 2 pt, no float too large"; fi; \
	exit $$status

submission-check: check
	@if grep -n "% FLAG:" main.tex supplement.tex $(SECTIONS); then \
	  echo "submission-check: the FLAG items above must be resolved before submission"; exit 1; fi; \
	echo "submission-check: no FLAG items left"

# Regenerates figures/*.pdf (except the hand-written TikZ figures/architecture.tex) and
# figures/FIGURE_SOURCES.md from ../data/claims.json, ../data/tidy/*.csv, ../PROVENANCE.md and
# references.bib. The script aborts instead of plotting when a value does not match its claim.
figures: $(FIG_VENV)/.installed
	"$(FIG_VENV)/bin/python" figures/make_figures.py

$(FIG_VENV)/.installed: figures/requirements.txt
	@mkdir -p "$(BUILD)"
	"$(PYTHON)" -m venv "$(FIG_VENV)"
	"$(FIG_VENV)/bin/python" -m pip install -q -r figures/requirements.txt
	@touch "$@"

clean:
	rm -rf "$(BUILD)"
