PYTHON ?= python3
VIVADO ?= vivado
JOBS ?= 1
CASES ?=
ACTIVE_CASES = $(shell $(PYTHON) -c "import json;print(' '.join(json.load(open('configs/integer.json'))))")
OUTPUT ?= build
BUNDLE ?=
WEIGHTS_URL ?=
STORAGE ?= $(CURDIR)/models
MODEL_PYTHON ?= $(CURDIR)/models/build/venv/bin/python
RUNS ?= build
MODEL_RUNS ?= models/results/accuracy
.DEFAULT_GOAL := help
.PHONY: lenet resnet mobile bert-base bert-large int ablation accuracy help list check hardware precision mx-hardware matrix-accuracy setup model-setup assets all models bert report lham fabm mx mx-accuracy weights
help:
	@printf '%s\n' 'make int          Integer multiplier experiments and CSVs' 'make ablation     Ablation experiments and CSV' 'make models       Evaluate all models' 'make lenet        Evaluate LeNet' 'make resnet       Evaluate ResNet-50' 'make mobile       Evaluate MobileNetV1-SSD' 'make bert-base    Evaluate BERT-base SST-2 and STS-B' 'make bert-large   Evaluate BERT-large SST-2 and STS-B' 'make all          Run all experiments' 'make mx           MX hardware experiments and CSVs' 'make accuracy     Gaussian-input accuracy and CSV' 'make report       Export existing results'
int:
	$(MAKE) hardware precision OUTPUT='$(OUTPUT)/integer'
	$(MAKE) report RUNS='$(OUTPUT)/integer' OUTPUT='$(OUTPUT)/integer' USE_PAPER_FABM=1
ablation:
	$(MAKE) hardware precision CASES='APESM-HP APESM-A APESM-B APESM-C APESM-BC' OUTPUT='$(OUTPUT)/ablation'
	$(MAKE) report RUNS='$(OUTPUT)/ablation' OUTPUT='$(OUTPUT)/ablation'
accuracy:
	$(MAKE) weights
	$(MAKE) matrix-accuracy
	$(MAKE) report
lham:
	$(MAKE) hardware CASES='LHAM1 LHAM2' OUTPUT='$(OUTPUT)/lham'
	$(MAKE) precision CASES='LHAM1 LHAM2' OUTPUT='$(OUTPUT)/lham'
	$(MAKE) report RUNS='$(OUTPUT)/lham' OUTPUT='$(OUTPUT)/lham'
fabm:
	$(MAKE) hardware CASES='FABM-18 FABM-20' OUTPUT='$(OUTPUT)/fabm'
	$(MAKE) report RUNS='$(OUTPUT)/fabm' OUTPUT='$(OUTPUT)/fabm' USE_PAPER_FABM=1
mx:
	$(MAKE) mx-hardware OUTPUT='$(OUTPUT)/mx-comparison'
	$(MAKE) report RUNS='$(OUTPUT)/mx-comparison' OUTPUT='$(OUTPUT)/mx-comparison'
mx-accuracy: matrix-accuracy
weights:
	$(if $(BUNDLE),$(PYTHON) -B scripts/assets.py import --bundle '$(BUNDLE)' --storage '$(STORAGE)',$(PYTHON) -B scripts/weights.py --base-url '$(WEIGHTS_URL)' --storage '$(STORAGE)')
report:
	$(PYTHON) -B scripts/report.py --runs '$(RUNS)' --models '$(MODEL_RUNS)' --output '$(OUTPUT)/report' $(if $(filter 1,$(USE_PAPER_FABM)),--use-paper-fabm)
list:
	$(PYTHON) -B experiments/run.py list
check:
	$(PYTHON) -B scripts/check.py
hardware:
	$(PYTHON) -B experiments/run.py hardware --vivado '$(VIVADO)' --jobs $(JOBS) --output '$(OUTPUT)' --cases $(if $(CASES),$(CASES),$(ACTIVE_CASES))
precision:
	$(PYTHON) -B experiments/run.py precision --vivado '$(VIVADO)' --jobs $(JOBS) --output '$(OUTPUT)' --cases $(if $(CASES),$(CASES),$(ACTIVE_CASES))
mx-hardware:
	$(PYTHON) -B experiments/run.py mx --vivado '$(VIVADO)' --jobs $(JOBS) --output '$(OUTPUT)' $(if $(CASES),--cases $(CASES),)
matrix-accuracy:
	$(MAKE) -C models lut
	$(MODEL_PYTHON) -B experiments/matrix/accuracy.py
setup:
	$(PYTHON) -m venv models/build/venv
	$(MODEL_PYTHON) -m pip install numpy==2.4.6
model-setup:
	$(MAKE) -C models setup PYTHON='$(MODEL_PYTHON)'
assets:
	$(PYTHON) -B scripts/assets.py import --bundle '$(BUNDLE)' --storage '$(STORAGE)'
all:
	$(MAKE) int
	$(MAKE) mx
	$(MAKE) models
	$(MAKE) accuracy
models: weights
	$(MAKE) -C models all PYTHON='$(MODEL_PYTHON)'
	$(MAKE) report
bert: weights
	$(MAKE) -C models bert PYTHON='$(MODEL_PYTHON)'
	$(MAKE) report

lenet resnet mobile: weights
	$(MAKE) -C models evaluate TASK=$@ PYTHON='$(MODEL_PYTHON)'
	$(MAKE) report
bert-base: weights
	$(MAKE) -C models evaluate TASK=base-sst2 PYTHON='$(MODEL_PYTHON)'
	$(MAKE) -C models evaluate TASK=base-stsb PYTHON='$(MODEL_PYTHON)'
	$(MAKE) report
bert-large: weights
	$(MAKE) -C models evaluate TASK=large-sst2 PYTHON='$(MODEL_PYTHON)'
	$(MAKE) -C models evaluate TASK=large-stsb PYTHON='$(MODEL_PYTHON)'
	$(MAKE) report
