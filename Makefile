# Local checks for vectorspace-ane. The same steps run in .github/workflows/ci.yml.
#
#   make test            fast checks: converter (not slow), Swift build + test, quantization (offline), ledger
#   make help            list the targets
#
# Everything this Makefile creates (virtual environments, Swift build products, pytest
# cache, temporary copies) goes under BUILD_DIR, which is git-ignored by default:
#
#   make test BUILD_DIR=/tmp/vectorspace-build
#
# Requirements: macOS 15 or newer on Apple silicon, Xcode / Swift 6.0+, Python 3.11.
# Nothing here downloads model weights or measures performance.

SHELL        := /bin/bash
.SHELLFLAGS  := -eu -o pipefail -c

BUILD_DIR    ?= $(CURDIR)/.make-build
PYTHON       ?= python3.11
UV           ?= $(shell command -v uv 2>/dev/null)
# Extra arguments for the installer, e.g. UV_ARGS=--offline to use only the uv cache.
UV_ARGS      ?=

CONV_VENV    := $(BUILD_DIR)/venv-converter
QUANT_VENV   := $(BUILD_DIR)/venv-quantization
TOOLS_VENV   := $(BUILD_DIR)/venv-tools
SWIFT_SCRATCH:= $(BUILD_DIR)/swift

# Keep Python from writing __pycache__ and pytest from writing .pytest_cache into the checkout.
PYENV        := PYTHONDONTWRITEBYTECODE=1
PYTEST_OPTS  := -p no:cacheprovider

# Install into a venv with uv when it is available (faster), otherwise with pip.
define make_venv
	@if [ -n "$(UV)" ]; then "$(UV)" venv -q --python "$(PYTHON)" "$(1)"; \
	 else "$(PYTHON)" -m venv "$(1)" && "$(1)/bin/python" -m pip install -q --upgrade pip; fi
endef
define pip_install
	@if [ -n "$(UV)" ]; then "$(UV)" pip install -q $(UV_ARGS) --python "$(1)/bin/python" $(2); \
	 else "$(1)/bin/python" -m pip install -q $(2); fi
endef

.PHONY: help test converter-test converter-test-slow swift-build swift-test \
        quantization-test ledger secrets-scan citation-check clean

help:
	@echo "make test                 converter-test swift-test quantization-test ledger"
	@echo "make converter-test       converter: pytest -m 'not slow' (PyTorch / numpy only, about a minute)"
	@echo "make converter-test-slow  converter: full pytest (converts and runs Core ML models; several minutes)"
	@echo "make swift-build          swift build of the runtime (Package.swift at the root)"
	@echo "make swift-test           swift test (pure-logic suites; model-dependent suites are skipped)"
	@echo "make quantization-test    quantization: patches applied in its own venv, pytest -m 'not slow', offline"
	@echo "make ledger               data/scripts/validate_ledger.py"
	@echo "make secrets-scan         gitleaks over the files git would track (.gitleaks.toml)"
	@echo "make citation-check       validate CITATION.cff (cffconvert)"
	@echo "make clean                remove BUILD_DIR ($(BUILD_DIR))"

test: converter-test swift-test quantization-test ledger

# ------------------------------------------------------------------ converter
$(CONV_VENV)/.installed: converter/requirements.txt
	$(call make_venv,$(CONV_VENV))
	$(call pip_install,$(CONV_VENV),-r converter/requirements.txt)
	@touch "$@"

# The package is put on PYTHONPATH instead of being installed, so that no build
# products (egg-info, build/) are written into converter/.
converter-test: $(CONV_VENV)/.installed
	cd converter && $(PYENV) PYTHONPATH="$(CURDIR)/converter/src" \
	  "$(CONV_VENV)/bin/python" -m pytest $(PYTEST_OPTS) -m "not slow" -q

converter-test-slow: $(CONV_VENV)/.installed
	mkdir -p "$(BUILD_DIR)/converter-work"
	cd converter && $(PYENV) PYTHONPATH="$(CURDIR)/converter/src" \
	  ANEFACTORY_TEST_WORKDIR="$(BUILD_DIR)/converter-work" \
	  "$(CONV_VENV)/bin/python" -m pytest $(PYTEST_OPTS) -q

# ------------------------------------------------------------------ Swift runtime
swift-build:
	swift build --scratch-path "$(SWIFT_SCRATCH)"

swift-test:
	swift test --scratch-path "$(SWIFT_SCRATCH)"

# ------------------------------------------------------------------ quantization
# apply_patches.py overwrites two files in the venv's site-packages (keeping .orig
# copies); this venv is used for nothing else.
$(QUANT_VENV)/.installed: quantization/requirements.txt
	$(call make_venv,$(QUANT_VENV))
	$(call pip_install,$(QUANT_VENV),-r quantization/requirements.txt pytest)
	$(PYENV) "$(QUANT_VENV)/bin/python" quantization/scripts/apply_patches.py apply
	@touch "$@"

quantization-test: $(QUANT_VENV)/.installed
	cd quantization && $(PYENV) HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
	  "$(QUANT_VENV)/bin/python" -m pytest $(PYTEST_OPTS) tests -m "not slow" -q

# ------------------------------------------------------------------ evidence ledger
ledger:
	$(PYENV) python3 data/scripts/validate_ledger.py

# ------------------------------------------------------------------ hygiene
# Scans a copy of exactly the files git would track (ignored local material such as
# _history/ and _internal/ is left out). Works before `git init` as well.
secrets-scan:
	@command -v gitleaks >/dev/null || { echo "gitleaks not found (brew install gitleaks)"; exit 1; }
	rm -rf "$(BUILD_DIR)/scan" "$(BUILD_DIR)/probe.git"
	mkdir -p "$(BUILD_DIR)/scan"
	if git rev-parse --git-dir >/dev/null 2>&1; then \
	  git ls-files -z --cached --others --exclude-standard; \
	else \
	  git init -q --bare "$(BUILD_DIR)/probe.git" && \
	  git --git-dir="$(BUILD_DIR)/probe.git" --work-tree=. ls-files -z --others --exclude-standard; \
	fi | rsync -a --from0 --files-from=- ./ "$(BUILD_DIR)/scan/"
	gitleaks dir "$(BUILD_DIR)/scan" --no-banner --redact --config "$(CURDIR)/.gitleaks.toml"

$(TOOLS_VENV)/.installed:
	$(call make_venv,$(TOOLS_VENV))
	$(call pip_install,$(TOOLS_VENV),cffconvert==2.0.0)
	@touch "$@"

citation-check: $(TOOLS_VENV)/.installed
	"$(TOOLS_VENV)/bin/cffconvert" --validate -i CITATION.cff

clean:
	rm -rf "$(BUILD_DIR)"
