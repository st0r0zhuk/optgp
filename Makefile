PYTHON ?= python3

.PHONY: benchmark
benchmark:
	@"$(PYTHON)" benchmark/reproduce.py
