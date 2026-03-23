# Archeo-Cluster

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Archaeological image analysis tool that uses OpenCV for object detection and K-Means clustering for artifact classification.

## Features

- **Object Detection**: Color-based segmentation using OpenCV
- **Feature Extraction**: Area, perimeter, centroid, circularity, aspect ratio
- **K-Means Clustering**: Automatic grouping with elbow method for optimal K
- **Spatial Analysis**: Average Nearest Neighbor (ANN) index for distribution patterns
- **GeoJSON Export**: QGIS-compatible output
- **Session Management**: Centralized storage for analysis results

## How It Works

Archeo-Cluster implements a three-stage analysis pipeline for archaeological imagery:

### 1. Detection using OpenCV

The detection stage uses color-based segmentation to identify archaeological objects:

- **Color Segmentation**: Converts images to HSV color space and applies range-based thresholding to isolate target colors (e.g., ceramic fragments)
- **Morphological Operations**: Applies opening/closing operations to clean noise and fill gaps
- **Contour Detection**: Identifies object boundaries using OpenCV's `findContours`
- **Feature Extraction**: Calculates geometric properties (area, perimeter, centroid, circularity, aspect ratio) for each detected object

### 2. Clustering using K-Means

The clustering stage groups detected objects by similarity:

- **Feature Normalization**: Scales extracted features to comparable ranges
- **Elbow Method**: Automatically determines optimal number of clusters (K) by analyzing within-cluster sum of squares (WCSS)
- **K-Means Fitting**: Assigns each object to a cluster based on feature similarity
- **Cluster Visualization**: Generates scatter plots and elbow curves for analysis

### 3. Spatial Analysis

The analysis stage examines distribution patterns:

- **Average Nearest Neighbor (ANN)**: Calculates the ratio of observed vs expected mean nearest-neighbor distances
- **Pattern Interpretation**: ANN < 1 indicates clustering, ANN > 1 indicates dispersion, ANN ≈ 1 indicates random distribution
- **GeoJSON Export**: Outputs results in GeoJSON format for GIS tools like QGIS

## What's New

See [CHANGELOG.md](CHANGELOG.md) for version history and release notes.

### Installation

```bash
# Clone and install
git clone https://github.com/kevingarcia/archeo-cluster.git
cd archeo-cluster
uv sync
```

### CLI Usage

```bash
# Show help
./run-cli --help

# Detect objects in images
./run-cli detect -i ./dataset -o ./results

# Run complete pipeline (detect -> cluster -> analyze)
./run-cli pipeline -i ./dataset

# With options
./run-cli detect -i ./dataset --color "#A98876" --min-area 50 --max-area 5000
./run-cli pipeline -i ./dataset --session "my_analysis"
```

### Alternative: Using uv run

```bash
uv run archeo-cluster --help
uv run archeo-cluster detect --input-dir ./data/raw/images
uv run archeo-cluster pipeline --input-dir ./dataset
```

### Python API

```python
from archeo_cluster.core.detection import ObjectDetector
from archeo_cluster.core.clustering import KMeansAnalyzer
from archeo_cluster.models import DetectionConfig, ClusteringConfig

# Detection
config = DetectionConfig(target_color="#A98876", min_area=50, max_area=5000)
detector = ObjectDetector(config)
results = detector.process_directory("./data/raw/images", "./output")

# Clustering
analyzer = KMeansAnalyzer(ClusteringConfig(max_k=10))
clusters = analyzer.process_features_csv("./output/features.csv", "./clusters")
```

## Project Structure

```
archeo-cluster/
├── src/archeo_cluster/
│   ├── cli/              # Command-line interface
│   ├── core/             # Core processing modules
│   │   ├── detection/    # OpenCV object detection
│   │   ├── clustering/   # K-Means analysis
│   │   ├── spatial/      # Spatial statistics
│   │   └── output/       # Session management
│   ├── models/           # Pydantic data models
│   ├── utils/            # Utility functions
│   └── config/           # Configuration management
├── tests/                # Test suite
└── dataset/              # Sample datasets
```

## Pipeline Overview

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   Images    │ -> │  Detection  │ -> │  Clustering │ -> │  Analysis   │
│             │    │  (OpenCV)   │    │  (K-Means)  │    │  (Spatial)  │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
                          │                  │                  │
                          v                  v                  v
                    features.csv      clustered.csv      statistics
                    contours.png      elbow_plot.png     ann_index
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `detect` | Detect archaeological objects using color segmentation |
| `cluster` | Perform K-Means clustering on detected features |
| `analyze` | Run spatial analysis on clustered data |
| `pipeline` | Run complete analysis pipeline |
| `sessions` | Manage analysis sessions |

## Configuration

Create a `config.yaml` file or use environment variables:

```yaml
detection:
  target_color: "#A98876"
  min_area: 50
  max_area: 5000
  kernel_size: [5, 5]

clustering:
  max_k: 10
  random_state: 42

paths:
  data_dir: ./data
  results_dir: ./results
```

## Development

```bash
uv sync              # Install dependencies
make test            # Run tests
make lint            # Lint code
make format          # Format code
make check           # Lint + test
```

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this tool in your research, please cite:

```bibtex
@article{garcia2025archeocluster,
  author = {Garcia, Kevin},
  title = {{Archeo-Cluster}: Archaeological Image Analysis with {OpenCV} Object Detection and {K-Means} Clustering},
  journal = {GitHub Repository},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/kevingarcia/archeo-cluster},
  note = {Version 0.1.0}
}
```

## Acknowledgments

This project was developed as part of a thesis on archaeological image analysis at the Universidad de San Carlos de Guatemala (USAC). The research focuses on applying computer vision and machine learning techniques to archaeological artifact classification.
