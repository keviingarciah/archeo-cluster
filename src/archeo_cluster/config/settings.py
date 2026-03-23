"""Application settings and configuration management."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from archeo_cluster.models import AppConfig

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Default configuration file paths
CONFIG_FILE_NAMES = ["config.yaml", "config.yml", ".archeo-cluster.yaml"]


def find_config_file() -> Path | None:
    """Find configuration file in current directory or parent directories.

    Returns:
        Path to config file if found, None otherwise.
    """
    current = Path.cwd()

    # Search current and parent directories
    for directory in [current, *current.parents]:
        for name in CONFIG_FILE_NAMES:
            config_path = directory / name
            if config_path.exists():
                return config_path

    return None


@lru_cache(maxsize=1)
def get_settings() -> AppConfig:
    """Get application settings, loading from config file if available.

    This function is cached to ensure configuration is only loaded once.

    Returns:
        AppConfig instance with loaded or default configuration.
    """
    # Check for config file
    config_path = find_config_file()

    if config_path is not None:
        logger.info("Loading configuration from %s", config_path)
        try:
            return AppConfig.from_yaml(config_path)
        except Exception as e:
            logger.warning("Failed to load config file: %s. Using defaults.", e)

    # Check environment variables for overrides
    config = AppConfig()

    # Override with environment variables if present
    if target_color := os.getenv("ARCHEO_TARGET_COLOR"):
        config.detection.target_color = target_color

    if min_area := os.getenv("ARCHEO_MIN_AREA"):
        config.detection.min_area = int(min_area)

    if max_area := os.getenv("ARCHEO_MAX_AREA"):
        config.detection.max_area = int(max_area)

    if max_k := os.getenv("ARCHEO_MAX_K"):
        config.clustering.max_k = int(max_k)

    if data_dir := os.getenv("ARCHEO_DATA_DIR"):
        config.paths.data_dir = Path(data_dir)

    if results_dir := os.getenv("ARCHEO_RESULTS_DIR"):
        config.paths.results_dir = Path(results_dir)

    if debug := os.getenv("ARCHEO_DEBUG"):
        config.debug = debug.lower() in ("true", "1", "yes")

    if log_level := os.getenv("ARCHEO_LOG_LEVEL"):
        config.log_level = log_level.upper()

    return config


def reset_settings() -> None:
    """Clear the settings cache, forcing reload on next access."""
    get_settings.cache_clear()
