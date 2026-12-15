PYTHON ?= build/venv/bin/python
BASE_PYTHON ?= python3
OUTPUT ?= results/accuracy
TASK ?= all
MODE ?=
.DEFAULT_GOAL := help
.PHONY: help setup lut all bert evaluate dry-run check-assets
help:
	@printf '%s\n' 'make setup       Create the model environment and build source adapters' 'make all         Evaluate all model tasks' 'make bert        Evaluate BERT tasks' 'make evaluate TASK=base-stsb  Evaluate one task' 'make lut         Generate the original HP/LP tables from RTL' 'make dry-run     Print task commands without inference'
setup:
	$(BASE_PYTHON) -m venv build/venv
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install --no-deps --target build/ort123 -r evaluation/requirements-ort123.txt
	$(PYTHON) -m pip install --no-deps --target build/ort132 -r evaluation/requirements-ort132.txt
	$(PYTHON) -B kernels/headers.py
	$(PYTHON) -B ../scripts/build_cuda.py
lut:
	$(BASE_PYTHON) -B kernels/lut.py
check-assets:
	$(BASE_PYTHON) -B ../scripts/assets.py check
all: evaluate
evaluate: check-assets lut
	$(PYTHON) -uB evaluation/evaluate.py --task $(TASK) --output-root '$(OUTPUT)' $(if $(MODE),--mode $(MODE),)
bert:
	$(MAKE) evaluate TASK=bert
dry-run:
	$(BASE_PYTHON) -B evaluation/evaluate.py --task $(TASK) --output-root '$(OUTPUT)' --dry-run
