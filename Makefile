export PYTHONPATH := src

.PHONY: test smoke run lint
test:
	python -m pytest -q
smoke:
	python -m fraudad.run --subsample 60000 --seeds 1 --out /tmp/fraud-smoke
run:
	python -m fraudad.run
lint:
	ruff check .
