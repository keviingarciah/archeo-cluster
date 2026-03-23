# AGENTS.md

Guidelines for AI coding agents working on the archeo-cluster project.

## Project Overview

Archaeological image analysis tool using OpenCV for object detection and K-Means clustering for artifact classification. Uses `src` layout with Python 3.11+.

## Build & Run Commands

### Quick Start (from project root)
```bash
uv sync                    # Install dependencies
./run-cli --help           # Show CLI help
./run-cli detect -i ./data/raw/images -o ./results  # Detect objects
./run-cli pipeline -i ./data/raw/images              # Full pipeline
```

### Setup
```bash
uv sync                    # Install dependencies
make install               # Alternative: install with make
```

### Testing
```bash
uv run pytest              # Run all tests
uv run pytest tests/unit/  # Run unit tests only
uv run pytest -x           # Stop on first failure
uv run pytest --cov=src/archeo_cluster  # With coverage
```

### Linting & Formatting
```bash
make lint                  # Run all linting
make format                # Format and fix
make check                 # Lint + test
```

### CLI Commands
```bash
# Core analysis commands
uv run archeo-cluster --help
uv run archeo-cluster detect -i ./data/raw/images -o ./results
uv run archeo-cluster pipeline -i ./data/raw/images

# Session management
uv run archeo-cluster sessions --list
uv run archeo-cluster sessions --latest
```

## Code Style Guidelines

### File Structure
```python
"""Module docstring describing purpose."""

from __future__ import annotations       # Always first import

import logging                            # Standard library
from pathlib import Path
from typing import TYPE_CHECKING

import cv2                                # Third-party
import numpy as np

from archeo_cluster.models import Config  # First-party (archeo_cluster.*)

if TYPE_CHECKING:                         # Type-only imports last
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)      # Module-level logger
```

### Import Rules
- Always use `from __future__ import annotations` at the top
- Group imports: stdlib → third-party → first-party → TYPE_CHECKING block
- Use absolute imports: `from archeo_cluster.models import X`
- Avoid star imports (`from x import *`)
- Put type-only imports in `if TYPE_CHECKING:` block

### Type Annotations
- All functions MUST have complete type hints
- Use `str | None` instead of `Optional[str]`
- Use `list[str]` instead of `List[str]` (built-in generics)
- Use `NDArray[np.uint8]` for numpy arrays with `from numpy.typing import NDArray`
- Use Pydantic models for configuration and data transfer

### Naming Conventions
- **Classes**: PascalCase (`ObjectDetector`, `DetectionConfig`)
- **Functions/Methods**: snake_case (`filter_contours`, `extract_features`)
- **Variables**: snake_case (`image_path`, `cluster_count`)
- **Constants**: UPPER_SNAKE_CASE (`CLUSTER_COLORS`, `SUPPORTED_EXTENSIONS`)
- **Private**: single underscore prefix (`_save_intermediate_images`)

### Docstrings (Google Style)
```python
def process_image(
    image: NDArray[np.uint8],
    config: DetectionConfig,
) -> DetectionResult:
    """Process an image and detect archaeological objects.

    Args:
        image: Input image in BGR format.
        config: Detection configuration parameters.

    Returns:
        DetectionResult containing detected objects and features.

    Raises:
        ValueError: If image is empty or has invalid dimensions.
    """
```

### Error Handling
- Use specific exceptions, not bare `except:`
- Log errors with `logger.error()` or `logger.warning()`
- Raise `ValueError` for invalid arguments
- Raise `FileNotFoundError` for missing files
- Use early returns to reduce nesting

### Class Design
- Use `@dataclass` for simple data containers
- Use Pydantic `BaseModel` for validated configuration
- Prefer composition over inheritance
- Inject dependencies through constructor

```python
@dataclass
class ObjectDetector:
    """Detector with injected configuration."""
    
    config: DetectionConfig = field(default_factory=DetectionConfig)
    save_intermediate: bool = True
```

### Path Handling
- Always use `pathlib.Path`, never string concatenation
- Use `Path.mkdir(parents=True, exist_ok=True)` for directory creation
- Accept `Path | str` in public APIs, convert internally

### Logging
- Use `logging` module, not `print()`
- Get logger at module level: `logger = logging.getLogger(__name__)`
- Use appropriate levels: DEBUG, INFO, WARNING, ERROR

## Project Structure

```
src/archeo_cluster/
├── cli/           # Typer CLI commands
├── core/          # Business logic
│   ├── detection/ # OpenCV object detection
│   ├── clustering/# K-Means analysis
│   ├── spatial/   # Spatial statistics
│   └── output/    # Session management and storage
├── models/        # Pydantic models
├── utils/         # Shared utilities
└── config/        # Configuration management
tests/
├── unit/          # Unit tests (mirror src structure)
├── integration/   # Integration tests
└── conftest.py    # Shared pytest fixtures
```

## Testing Guidelines

- Test files: `test_<module>.py`
- Test classes: `class Test<ClassName>:`
- Test methods: `def test_<behavior>():`
- Use fixtures from `conftest.py`
- Follow AAA pattern: Arrange, Act, Assert
- Mock external dependencies (file I/O, OpenCV for unit tests)

## Key Configuration

- **Line length**: 100 characters
- **Python version**: 3.11+
- **Package manager**: uv
- **Linter**: ruff
- **Type checker**: mypy (strict mode)
- **Test framework**: pytest

## Changelog Policy

- **Every change MUST update CHANGELOG.md**: When implementing a new feature, bugfix, or any significant change, update the CHANGELOG.md file
- **Version bumps**: Bugfixes increment the patch version (e.g., 0.1.0 → 0.1.1)
- **Follow Keep a Changelog format**: Use Added/Changed/Deprecated/Removed/Fixed/Security sections as appropriate
- **Update pyproject.toml version**: When releasing a new version, also update the version in pyproject.toml
