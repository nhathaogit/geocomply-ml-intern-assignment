PYTHON ?= python3.13
VENV ?= .venv
DATA_DIR ?= data
RUN_DIR ?= runs
ARTIFACT ?= artifacts/model.joblib
VENV_PYTHON = $(VENV)/bin/python

.PHONY: setup run train benchmark

setup:
	"$(PYTHON)" -m venv "$(VENV)"
	"$(VENV_PYTHON)" -m pip install -r requirements-experiments.txt

run:
	"$(VENV_PYTHON)" eval.py replay --data-dir "$(DATA_DIR)" --artifact "$(ARTIFACT)" --output-dir "$(RUN_DIR)/replay"

train:
	"$(VENV_PYTHON)" eda.py --train M2 --select-c --data-dir "$(DATA_DIR)" --artifact "$(ARTIFACT)"

benchmark:
	"$(VENV_PYTHON)" eval.py benchmark --data-dir "$(DATA_DIR)" --output-dir "$(RUN_DIR)/benchmark"
	"$(VENV_PYTHON)" generalization.py --data-dir "$(DATA_DIR)" --output-dir "$(RUN_DIR)/v21"
	"$(VENV_PYTHON)" visualize.py --input-dir "$(RUN_DIR)/benchmark"
	"$(VENV_PYTHON)" visualize.py --v21-dir "$(RUN_DIR)/v21"
