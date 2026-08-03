PYTHON ?= python

.PHONY: install test baseline robustness clean

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) src/gold_volatility_thesis_pipeline.py --self-test

baseline:
	$(PYTHON) src/gold_volatility_thesis_pipeline.py

robustness:
	$(PYTHON) src/gold_volatility_thesis_pipeline.py --run-all-robustness

clean:
	rm -rf gold_thesis_corrected_outputs
