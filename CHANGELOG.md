# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.1] - 2026-03-23

### Fixed

- Restored permissive default values in `DetectionConfig` to recover archaeological artifact detection accuracy (58% detection loss in v0.2.0):
  - `saturation_offset`: restored from 30 to 50
  - `value_offset`: restored from 30 to 50
  - `min_circularity`: changed from 0.15 to 0.0 (disabled by default)
  - `min_solidity`: changed from 0.4 to 0.0 (disabled by default)
  - `min_extent`: changed from 0.2 to 0.0 (disabled by default)
- Shape filtering is now opt-in: users must explicitly set shape parameters to filter contours

## [0.2.0] - 2026-03-23

### Added

- **Shape-based contour filtering**: New parameters in `DetectionConfig` for filtering contours by morphological shape features:
  - `min_circularity` (default: 0.15): Filter out irregular shapes like leaf stems
  - `min_solidity` (default: 0.4): Filter out concave/fragmented contours
  - `min_extent` (default: 0.2): Filter out sparse/irregular shapes
  - `max_aspect_ratio` (default: 5.0): Filter out elongated shapes
- **Auto-calibration mode**: New `auto_calibrate` flag (default: False) in `DetectionConfig` to automatically determine optimal shape thresholds from detected contours
- **Calibration API**: New module `archeo_cluster.core.detection.calibration` with `CalibratedThresholds` dataclass and `calibrate_from_sample()` function
- **Extended filter_contours()**: Now accepts shape parameters and returns tuple of (filtered_contours, filtered_features) to avoid recomputation

### Changed

- **[BREAKING]** Reduced default HSV color range parameters for tighter color matching:
  - `saturation_offset`: changed from 50 to 30
  - `value_offset`: changed from 50 to 30
- **[BREAKING]** `filter_contours()` return type changed from `list[NDArray]` to `tuple[list[NDArray], list[ContourFeatures]]`. Code calling `filter_contours()` must be updated to unpack the tuple or use `contours, _ = filter_contours(...)`.
- Detection pipeline now extracts features before filtering to enable shape-based filtering

### Fixed

- Detection pipeline reordered to compute features before contour filtering for performance optimization

### Documentation

- Added comprehensive docstrings for all new parameters and functions
- Updated code comments to explain shape filtering logic

## [0.1.2] - 2026-03-23

### Fixed

- Increased `max_area` default from 5000 to 500000 pixels in contour filtering to properly detect larger archaeological artifacts

## [0.1.1] - 2026-03-23

### Fixed

- Added `types-psutil` to dev dependencies for MyPy type checking support
- Added `psutil.*` to mypy overrides to ignore missing imports
- Created `py.typed` marker file in `src/archeo_cluster/` for PEP 561 compliance

## [0.1.0] - 2025-03-20

### Added

- Initial release of archeo-cluster archaeological image analysis tool
- Object detection module with color-based segmentation using OpenCV
- Feature extraction for area, perimeter, centroid, circularity, and aspect ratio
- K-Means clustering with automatic optimal K selection using elbow method
- Spatial analysis with Average Nearest Neighbor (ANN) index for distribution patterns
- GeoJSON export for QGIS compatibility
- Session management for centralized storage of analysis results
- CLI interface with detect, cluster, analyze, pipeline, and sessions commands
- Python API for programmatic access to all functionality
- Configuration via YAML files or environment variables
- Comprehensive test suite with pytest

### Changed

- N/A (initial release)

### Deprecated

- N/A (initial release)

### Removed

- N/A (initial release)

### Fixed

- N/A (initial release)

### Security

- N/A (initial release)

[Unreleased]: https://github.com/kevingarcia/archeo-cluster/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/kevingarcia/archeo-cluster/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/kevingarcia/archeo-cluster/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/kevingarcia/archeo-cluster/releases/tag/v0.1.0