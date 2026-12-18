.PHONY: install install-server fmt check test build
install-server:
	bash scripts/install_server.sh
install:
	uv pip install -e ".[dev]"
fmt:
	ruff format src tests && ruff check --fix src tests
check:
	ruff check src tests && pytest -q
test:
	pytest -q
build:
	rm -rf dist && python -m build && twine check dist/*
