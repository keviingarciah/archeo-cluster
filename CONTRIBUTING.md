# Contributing to Archeo-Cluster

Thank you for your interest in contributing to Archeo-Cluster! This document provides guidelines and instructions for contributing.

## Table of Contents

- [Development Setup](#development-setup)
- [Development Workflow](#development-workflow)
- [Code Style](#code-style)
- [Testing](#testing)
- [Pull Request Process](#pull-request-process)
- [Reporting Issues](#reporting-issues)

## Development Setup

### Prerequisites

- Python 3.11 or higher
- [uv](https://docs.astral.sh/uv/) package manager (recommended)

### Installation

1. **Fork and clone the repository:**

   ```bash
   git clone https://github.com/YOUR_USERNAME/archeo-cluster.git
   cd archeo-cluster
   ```

2. **Install dependencies with uv:**

   ```bash
   uv sync --extra dev
   ```

   Or with pip:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -e ".[dev]"
   ```

3. **Install pre-commit hooks:**

   ```bash
   uv run pre-commit install
   ```

4. **Verify installation:**

   ```bash
   make check
   ```

## Development Workflow

### Running the CLI

```bash
uv run archeo-cluster --help
```

### Running Tests

```bash
# Run all tests
make test

# Run with coverage report
uv run pytest --cov=src/archeo_cluster --cov-report=html

# Run specific test file
uv run pytest tests/unit/test_detection.py

# Run tests matching a pattern
uv run pytest -k "test_filter"
```

### Code Quality

```bash
# Run all checks (lint + type check + tests)
make check

# Lint only
make lint

# Format code
make format

# Type check only
uv run mypy src
```

## Code Style

This project uses:

- **[ruff](https://docs.astral.sh/ruff/)** for linting and formatting
- **[mypy](https://mypy.readthedocs.io/)** for static type checking

### Style Guidelines

1. **Type hints**: All functions must have type annotations
2. **Docstrings**: Use Google-style docstrings for all public functions/classes
3. **Imports**: Let ruff handle import sorting (isort rules)
4. **Line length**: Maximum 100 characters

### Example Function

```python
from __future__ import annotations

import numpy as np


def calculate_centroid(contour: np.ndarray) -> tuple[int, int]:
    """Calculate the centroid of a contour.

    Args:
        contour: OpenCV contour array of shape (N, 1, 2).

    Returns:
        Tuple of (x, y) coordinates of the centroid.

    Raises:
        ValueError: If contour has zero area.
    """
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        raise ValueError("Cannot calculate centroid for zero-area contour")
    
    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])
    return cx, cy
```

## Testing

### Test Structure

```
tests/
├── conftest.py          # Shared fixtures
├── unit/                # Unit tests
│   ├── test_detection.py
│   ├── test_clustering.py
│   └── test_spatial.py
└── integration/         # Integration tests
    └── test_pipeline.py
```

### Writing Tests

- Use pytest fixtures for common setup
- Follow AAA pattern (Arrange, Act, Assert)
- Use descriptive test names: `test_filter_contours_removes_small_areas`
- Mock external dependencies (file I/O, OpenCV operations for unit tests)

### Test Fixtures

Common fixtures are defined in `tests/conftest.py`:

```python
import pytest
import numpy as np

@pytest.fixture
def sample_contour() -> np.ndarray:
    """Create a sample rectangular contour for testing."""
    return np.array([[[0, 0]], [[100, 0]], [[100, 100]], [[0, 100]]])

@pytest.fixture
def sample_features() -> dict:
    """Create sample feature data for testing."""
    return {
        "area": 10000,
        "perimeter": 400,
        "centroid_x": 50,
        "centroid_y": 50,
    }
```

## Pull Request Process

1. **Create a feature branch:**

   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes** with clear, atomic commits

3. **Ensure all checks pass:**

   ```bash
   make check
   ```

4. **Push your branch and create a Pull Request**

5. **Fill out the PR template** completely

6. **Address review feedback** promptly

### Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation changes
- `refactor:` Code refactoring (no functional changes)
- `test:` Adding or updating tests
- `chore:` Maintenance tasks

**Examples:**

```
feat: add CSV export for clustering results
fix: handle zero-area contours in centroid calculation
docs: update installation instructions for uv
refactor: extract color conversion to utility module
test: add unit tests for elbow method
```

## Reporting Issues

### Bug Reports

Please include:

- Python version (`python --version`)
- Operating system
- Package version (`archeo-cluster --version`)
- Steps to reproduce
- Expected vs actual behavior
- Error messages/tracebacks

### Feature Requests

Please include:

- Use case description
- Proposed solution (if any)
- Alternatives considered

## Questions?

- Open a [Discussion](https://github.com/kevingarcia/archeo-cluster/discussions) for questions
- Open an [Issue](https://github.com/kevingarcia/archeo-cluster/issues) for bugs or feature requests

## Code of Conduct

Be respectful and inclusive. We follow the [Contributor Covenant](https://www.contributor-covenant.org/).
