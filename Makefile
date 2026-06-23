# ======================================================================
# Constraint-Aware Feature Selection -- reproduction pipeline
# ======================================================================
PY ?= python3

.PHONY: help install data structure rq1 rq2 rq3 figures all smoke paper clean

help:
	@echo "Targets:"
	@echo "  install   - pip install -r requirements.txt"
	@echo "  smoke     - run the end-to-end pipeline on synthetic data (no big downloads)"
	@echo "  data      - discover OpenML ids, cache TuxKConfig, validate DIMACS presence"
	@echo "  structure - build per-version structural metrics from DIMACS formulas"
	@echo "  rq1       - RQ1: structure vs empirical importance / size effect"
	@echo "  rq2       - RQ2: selector x predictor x seed comparison + significance"
	@echo "  rq3       - RQ3: stability (Nogueira) + cross-version transfer"
	@echo "  figures   - render all figures + LaTeX tables into paper/figures/"
	@echo "  all       - data -> structure -> rq1 -> rq2 -> rq3 -> figures"
	@echo "  paper     - build paper/main.pdf (needs latexmk)"
	@echo "  clean     - remove caches/results (keeps the downloaded DIMACS dataset)"

install:
	$(PY) -m pip install -r requirements.txt

smoke:
	$(PY) tests/smoke_test.py

data:
	$(PY) scripts/00_download_data.py

structure:
	$(PY) scripts/01_build_structure.py

rq1:
	$(PY) scripts/02_run_rq1.py

rq2:
	$(PY) scripts/03_run_rq2.py

rq3:
	$(PY) scripts/04_run_rq3.py

figures:
	$(PY) scripts/05_make_figures.py

all: data structure rq1 rq2 rq3 figures

paper:
	cd paper && latexmk -pdf main.tex

clean:
	rm -rf data/cache/* data/structure/* results/* paper/figures/*.pdf paper/figures/*.tex
	@echo "cleaned caches/results (DIMACS dataset under data/ left intact)"
