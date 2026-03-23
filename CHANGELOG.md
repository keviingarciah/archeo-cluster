# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/kevingarcia/archeo-cluster/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/kevingarcia/archeo-cluster/releases/tag/v0.1.0