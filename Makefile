IHV_DIR ?= ../ihv
IHV_ROOT := $(abspath $(IHV_DIR))
PYTHON ?= $(if $(wildcard .venv/bin/python),./.venv/bin/python,python3)
export IHV_DIR := $(IHV_ROOT)
export PYTHONPATH := $(CURDIR)/src:$(IHV_ROOT)
TEST_WORKERS ?= 2
IMAGE ?= mcp-gpu
# Lint reads our files: the files that git tracks, less imported files that .gitattributes
# marks with ihv-lint-exclude, as in the paired IHV checkout. Run git add on a new file first.
# IHV dev/tools/lint_scope.py writes .prettierignore, .markdownlint-cli2.jsonc, and the Ruff
# extend-exclude block from the same files, and lint fails when they are stale.
LINT_PATH_EXCLUSIONS = ':(exclude,attr:ihv-lint-exclude)**'
TRACKED_LINT_FILES = git ls-files -z -- $(LINT_PATH_EXCLUSIONS)
PYTHON_PATHS = '*.py' '*.pyi' '*.ipynb'
PRETTIER = $(IHV_ROOT)/node_modules/.bin/prettier
MARKDOWNLINT = $(IHV_ROOT)/node_modules/.bin/markdownlint-cli2
.DEFAULT_GOAL := help
.PHONY: help all lint test plan publish reconcile serve

help:
	@printf '%s\n' 'make all: validate standalone MCP with the paired IHV checkout' \
	  'make plan IMAGE=mcp-gpu: export and hash native image inputs' \
	  'make publish IMAGE=mcp-gpu: publish through native Kubernetes controls' \
	  'make serve: start the local MCP server'

all: lint test

lint:
	$(PYTHON) -m dev.tools.lint_scope check
	$(TRACKED_LINT_FILES) | xargs -0 $(PRETTIER) --check --ignore-unknown --ignore-path .prettierignore
	$(TRACKED_LINT_FILES) '*.md' | xargs -0 $(MARKDOWNLINT)
	$(TRACKED_LINT_FILES) $(PYTHON_PATHS) | xargs -0 $(PYTHON) -m ruff format --check
	$(TRACKED_LINT_FILES) $(PYTHON_PATHS) | xargs -0 $(PYTHON) -m ruff check
	$(TRACKED_LINT_FILES) '*.py' ':(exclude)tests/**' | xargs -0 env \
		MYPYPATH="$(CURDIR)/src:$(IHV_ROOT)" $(PYTHON) -m mypy --explicit-package-bases
	$(PYTHON) scripts/check_node_policy.py
	$(PYTHON) -m k8s.dev.check_k8s_resource_ratio --root . --manifest-dir k8s
	$(PYTHON) -m dev.checks.check_ini_files supervisord.conf
	$(TRACKED_LINT_FILES) '*.sh' | xargs -0 shellcheck -x -P SCRIPTDIR --severity=warning
	$(TRACKED_LINT_FILES) ':(glob)**/Dockerfile*' | xargs -0 hadolint

test:
	mkdir -p tmp
	$(PYTHON) -m pytest -W error -n $(TEST_WORKERS) --basetemp=tmp/pytest tests

plan:
	$(PYTHON) scripts/image_pipeline.py --image $(IMAGE) --report tmp/image-review/$(IMAGE).json

publish:
	$(PYTHON) scripts/image_pipeline.py --image $(IMAGE) --publish --report tmp/image-review/$(IMAGE).json

reconcile:
	$(PYTHON) scripts/image_pipeline.py --reconcile --report tmp/image-review/$(IMAGE).json

serve:
	$(PYTHON) -m ihv.mcp_server
