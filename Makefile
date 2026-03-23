.PHONY: install test lint format check clean docs build publish pre-commit setup-hooks

# Default target
help:
	@echo "Available commands:"
	@echo "  make install    - Install dependencies with uv"
	@echo "  make test       - Run tests with pytest"
	@echo "  make lint       - Run linting and type checking"
	@echo "  make format     - Format code with ruff"
	@echo "  make check      - Run all checks (lint + test)"
	@echo "  make clean      - Remove build artifacts"
	@echo "  make build      - Build package"
	@echo "  make publish    - Publish to PyPI"

# Install dependencies
install:
	uv sync --extra dev

# Run tests
test:
	uv run pytest

# Run tests with coverage
test-cov:
	uv run pytest --cov=src/archeo_cluster --cov-report=html --cov-report=term-missing

# Lint code
lint:
	uv run ruff check src tests
	uv run ruff format --check src tests
	uv run mypy src

# Format code
format:
	uv run ruff format src tests
	uv run ruff check --fix src tests

# Run all checks
check: lint test

# Clean build artifacts
clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
	rm -rf dist build *.egg-info
	rm -rf .venv
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

# Build documentation
docs:
	@echo "Documentation build not yet configured"

# Build package
build:
	uv build

# Publish to PyPI
publish:
	uv publish

# Pre-commit hooks
pre-commit:
	uv run pre-commit run --all-files

# Setup pre-commit
setup-hooks:
	uv run pre-commit install
