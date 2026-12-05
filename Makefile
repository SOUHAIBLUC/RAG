install:
	uv sync

.PHONY: run debug

run:
	PAGER=cat uv run python -m src

debug:
	PAGER=cat uv run python -m src --help

clean:
	find . -type d -name "__pycache__" -not -path "./.venv/*" -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache

lint:
	uv run flake8 src
	uv run mypy src --explicit-package-bases --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 src
	uv run mypy src --explicit-package-bases --strict --disable-error-code=import-untyped