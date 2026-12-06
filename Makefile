PY ?= python3
export PYTHONPATH := src

.PHONY: run test docker demo

# One-command execution: tests + full benchmark, well under 3 minutes.
run: test
	$(PY) -m mm.benchmark --seeds 10 --steps 5000 --out results

test:
	$(PY) -m pytest -q

docker:
	docker build -t yubi-mm . && docker run --rm yubi-mm
