#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = IND1
PYTHON_VERSION = 3.12
PYTHON_INTERPRETER = python

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python dependencies
.PHONY: requirements
requirements:
	pip install -e .
	



## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	ruff format --check
	ruff check

## Format source code with ruff
.PHONY: format
format:
	ruff check --fix
	ruff format



## Run tests
.PHONY: test
test:
	python -m pytest tests




#################################################################################
# PROJECT RULES                                                                 #
#################################################################################


## Make dataset ICEWS
.PHONY: data_icews
data_icews: requirements
	$(PYTHON_INTERPRETER) -m src.dataset main


## Make dataset UPFD
.PHONY: data_upfd
data_upfd: requirements
	$(PYTHON_INTERPRETER) -m fake_news.dataset main


## Make plots
.PHONY: plots
plots: requirements
	$(PYTHON_INTERPRETER) -m src.plots

## Make UPFD plot
.PHONY: plot-upfd
plot-upfd: requirements
	$(PYTHON_INTERPRETER) -m fake_news.plots


## Run analysis for UPFD (single dataset/split) via module
.PHONY: analysis
NAME ?= gossipcop
SPLIT ?= train
FEATURE ?= bert
MAX ?= -1
OUT ?=
PLOT_DIR ?= data/analysis/upfd/plots

analysis: requirements
	@echo "Running analysis: name=$(NAME) split=$(SPLIT) feature=$(FEATURE) max=$(MAX)"
	@if [ -z "$(OUT)" ]; then \
		OUT=\"data/analysis/upfd/$(NAME)_$(SPLIT).csv\"; \
	fi; \
	$(PYTHON_INTERPRETER) -m fake_news.analysis.graph_stats --name $(NAME) --feature $(FEATURE) --split $(SPLIT) --max $(MAX) --out $$OUT --plot --plot-dir $(PLOT_DIR) --save-summary


## Run analysis for both datasets and all splits (full batch)
.PHONY: analysis-upfd
analysis-upfd: requirements
	@echo "Running full UPFD analysis for politifact and gossipcop (all splits)"
	for d in politifact gossipcop; do \
		for s in train val test; do \
			$(PYTHON_INTERPRETER) -m fake_news.analysis.graph_stats --name $$d --feature bert --split $$s --max -1 --out data/analysis/upfd/$$d_$$s.csv --plot --plot-dir data/analysis/upfd/plots --save-summary; \
		done; \
	done

## Make serenity plot
.PHONY: plot-serenity
plot-serenity: requirements
	$(PYTHON_INTERPRETER) -m src.plots \
	--output-name "baseline_january" \
	--start-day 0 \
	--end-day 14 \
	--min-conflict 1 \
	--min-coop 1


## Make Syria crisis plot
.PHONY: plot-syria
plot-syria: requirements
	$(PYTHON_INTERPRETER) -m src.plots \
	--output-name "syria_crisis" \
	--start-day 96 \
	--end-day 105 \
	--min-conflict 1
	--min-coop 3


## Make test crisis plot
.PHONY: plot-test
plot-test: requirements
	$(PYTHON_INTERPRETER) -m src.plots \
	--data-file "data/processed/ICEWS18/processed/test.pt" \
	--output-name "test_ground_truth" \
	--start-day 271 \
	--end-day 280 \
	--min-conflict 1 \
	--min-coop 3


## Train RE-NET (original repo)
.PHONY: train-re-net-orig
train-re-net-orig: requirements
	$(PYTHON_INTERPRETER) -m src.modeling.run_renet \
	--dataset ICEWS18 \
	--gpu 0

## Train UPFD (GraphSAGE baseline)
.PHONY: train-upfd
train-upfd: requirements
	$(PYTHON_INTERPRETER) -m fake_news.modeling.train_graphsage

## Train UPFD paper-style model
.PHONY: train-upfd-paper
train-upfd-paper: requirements
	$(PYTHON_INTERPRETER) -m fake_news.modeling.train_upfd_paper

## Visualize predictions on UPFD graphs (single dataset/split)
NAME ?= gossipcop
SPLIT ?= test
FEATURE ?= bert
MODEL_PATH ?= models/upfd_gossipcop_bert_sage.pth
N_SAMPLES ?= 10

.PHONY: predict-upfd
predict-upfd: requirements
	@echo "Visualizing predictions: name=$(NAME) split=$(SPLIT) feature=$(FEATURE) samples=$(N_SAMPLES)"
	$(PYTHON_INTERPRETER) -m fake_news.modeling.predict \
		--name $(NAME) \
		--split $(SPLIT) \
		--feature $(FEATURE) \
		--model-path $(MODEL_PATH) \
		--output-dir data/predictions/$(NAME)_$(SPLIT) \
		--n-samples $(N_SAMPLES) \
		--show-true-labels

## Visualize predictions for all dataset/split combinations
.PHONY: predict-upfd-batch
predict-upfd-batch: requirements
	@echo "Batch visualizing predictions for all splits"
	for d in politifact gossipcop; do \
		for s in train val test; do \
			$(PYTHON_INTERPRETER) -m fake_news.modeling.predict \
				--name $$d \
				--split $$s \
				--feature bert \
				--model-path models/upfd_$$d_bert_sage.pth \
				--output-dir data/predictions/$$d_$$s \
				--n-samples 5 \
				--show-true-labels || true; \
		done; \
	done

## Train RE-NET (faithful implementation)
.PHONY: train-re-net
train-re-net: requirements
	$(PYTHON_INTERPRETER) -m src.modeling.train main \
	--dataset ICEWS18 \
	--max-epochs 1 \
	--batch-size 1024

## Evaluate RE-NET on validation and test sets
.PHONY: eval-re-net
eval-re-net: requirements
	$(PYTHON_INTERPRETER) -m src.modeling.train eval-model \
	--dataset ICEWS18 \
	--checkpoint renet_final.pth

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
