IHV_DIR ?= ../ihv
IHV_ROOT := $(abspath $(IHV_DIR))
PYTHON ?= $(if $(wildcard .venv/bin/python),./.venv/bin/python,python3)
export IHV_DIR := $(IHV_ROOT)
export PYTHONPATH := $(CURDIR)/src:$(IHV_ROOT)
TEST_WORKERS ?= 2
IMAGE ?= mcp-gpu
.DEFAULT_GOAL := help
.PHONY: help all lint test plan publish reconcile serve

help:
	@printf '%s\n' 'make all: validate standalone MCP with the paired IHV checkout' \
	  'make plan IMAGE=mcp-gpu: export and hash native image inputs' \
	  'make publish IMAGE=mcp-gpu: publish through native Kubernetes controls' \
	  'make serve: start the local MCP server'

all: lint test

lint:
	$(IHV_ROOT)/node_modules/.bin/prettier --check .
	$(IHV_ROOT)/node_modules/.bin/markdownlint-cli2 '*.md'
	$(PYTHON) -m ruff format --check src scripts dev tests
	$(PYTHON) -m ruff check src scripts dev tests
	MYPYPATH="$(CURDIR)/src:$(IHV_ROOT)" $(PYTHON) -m mypy --explicit-package-bases src scripts dev
	$(PYTHON) scripts/check_node_policy.py
	$(PYTHON) -m k8s.dev.check_k8s_resource_ratio --root . --manifest-dir k8s
	$(PYTHON) -m dev.checks.check_ini_files supervisord.conf
	shellcheck -x -P SCRIPTDIR --severity=warning scripts/*.sh
	hadolint Dockerfile Dockerfile.gpu Dockerfile.combined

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
