"""Object detector using OpenCV color-based segmentation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from archeo_cluster.core.detection.calibration import calibrate_from_sample
from archeo_cluster.core.detection.contours import (
    draw_contours,
    filter_contours,
    find_contours,
)
from archeo_cluster.core.detection.features import extract_features_batch
from archeo_cluster.models import (
    BatchDetectionResult,
    ContourFeatures,
    DetectedObject,
    DetectionConfig,
    DetectionResult,
)
from archeo_cluster.utils import generate_color_range, list_images, load_image, save_image

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


@dataclass
class ObjectDetector:
    """Detector for archaeological objects using color-based segmentation.

    This class implements a pipeline for detecting objects in images based on
    color segmentation in HSV color space, followed by morphological operations,
    contour detection, and optional shape-based filtering.

    Attributes:
        config: Detection configuration parameters.
        save_intermediate: Whether to save intermediate processing images.
    """

    config: DetectionConfig = field(default_factory=DetectionConfig)
    save_intermediate: bool = True

    def detect(
        self,
        image: NDArray[Any],
        image_name: str = "image",
    ) -> DetectionResult:
        """Detect objects in a single image.

        Args:
            image: Input image in BGR format.
            image_name: Name identifier for the image.

        Returns:
            DetectionResult containing detected objects and their features.
        """
        result = DetectionResult(image_name=image_name)

        # Generate color range from config
        lower, upper = generate_color_range(
            self.config.target_color,
            self.config.hue_offset,
            self.config.saturation_offset,
            self.config.value_offset,
        )

        # Step 1: Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        if self.save_intermediate:
            result.processing_steps["01_hsv"] = hsv

        # Step 2: Create mask
        mask = cv2.inRange(hsv, lower, upper)
        if self.save_intermediate:
            result.processing_steps["02_mask_initial"] = mask

        # Ensure mask is uint8
        if mask.dtype != np.uint8:
            mask = mask.astype(np.uint8)

        # Step 3: Morphological operations
        kernel = np.ones(self.config.kernel_size, np.uint8)
        mask_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        if self.save_intermediate:
            result.processing_steps["03_mask_closed"] = mask_closed

        mask_opened = cv2.morphologyEx(mask_closed, cv2.MORPH_OPEN, kernel)
        if self.save_intermediate:
            result.processing_steps["04_mask_morph_final"] = mask_opened

        # Step 4: Find contours
        contours = find_contours(mask_opened)
        logger.debug("Found %d raw contours in %s", len(contours), image_name)

        if self.save_intermediate:
            raw_contours_img = draw_contours(image, contours, color=(0, 0, 255))
            result.processing_steps["05_raw_contours"] = raw_contours_img

        # Step 5: Extract features (before filtering for shape-based filtering)
        features = extract_features_batch(contours)

        # Step 6: Filter contours (with shape filtering)
        filtered, filtered_features = self._filter_with_shape_params(contours, features)

        # Step 7: Create detected objects
        for idx, feat in enumerate(filtered_features):
            detected_obj = DetectedObject(
                image_name=image_name,
                contour_index=idx,
                features=feat,
            )
            result.objects.append(detected_obj)

        result.contours = filtered

        # Step 8: Draw final contours
        if self.save_intermediate and filtered:
            final_img = draw_contours(image, filtered, color=(0, 255, 0), thickness=3)
            result.processing_steps["06_filtered_contours_final"] = final_img

        logger.info("Detected %d objects in %s", result.count, image_name)
        return result

    def _filter_with_shape_params(
        self,
        contours: list[NDArray[Any]],
        features: list[ContourFeatures],
    ) -> tuple[list[NDArray[Any]], list[ContourFeatures]]:
        """Filter contours using shape parameters from config.

        If auto_calibrate is enabled and sufficient contours are available,
        calibrates thresholds from the detected contours and re-filters.

        Args:
            contours: List of contours to filter.
            features: Pre-computed features for each contour.

        Returns:
            Tuple of (filtered_contours, filtered_features).
        """
        # Initial filtering with configuration parameters
        min_circularity = self.config.min_circularity
        min_solidity = self.config.min_solidity
        min_extent = self.config.min_extent
        max_aspect_ratio = self.config.max_aspect_ratio

        # If auto_calibrate is enabled, calibrate thresholds from detected contours
        if self.config.auto_calibrate and len(contours) >= 3:
            logger.debug("Auto-calibrating thresholds from %d contours", len(contours))
            try:
                calibrated = calibrate_from_sample(
                    contours, percentile=self.config.calibration_percentile
                )
                # Override config thresholds with calibrated values
                min_circularity = calibrated.min_circularity
                min_solidity = calibrated.min_solidity
                min_extent = calibrated.min_extent
                max_aspect_ratio = calibrated.max_aspect_ratio
                logger.debug(
                    "Calibrated thresholds: circ=%.3f, sol=%.3f, ext=%.3f, ar=%.1f "
                    "(confidence=%.2f, n=%d)",
                    min_circularity,
                    min_solidity,
                    min_extent,
                    max_aspect_ratio,
                    calibrated.confidence,
                    calibrated.sample_size,
                )
            except ValueError as e:
                logger.warning("Auto-calibration failed: %s. Using config thresholds.", e)

        # Apply filtering
        filtered_contours, filtered_features = filter_contours(
            contours,
            min_area=self.config.min_area,
            max_area=self.config.max_area,
            min_circularity=min_circularity,
            min_solidity=min_solidity,
            min_extent=min_extent,
            max_aspect_ratio=max_aspect_ratio,
            features=features,
        )

        logger.debug(
            "Filtered to %d contours (min_area=%d, max_area=%d, "
            "min_circ=%.3f, min_sol=%.3f, min_ext=%.3f, max_ar=%.1f)",
            len(filtered_contours),
            self.config.min_area,
            self.config.max_area,
            min_circularity,
            min_solidity,
            min_extent,
            max_aspect_ratio,
        )

        return filtered_contours, filtered_features

    def detect_from_path(self, image_path: Path | str) -> DetectionResult:
        """Detect objects in an image from file path.

        Args:
            image_path: Path to the image file.

        Returns:
            DetectionResult for the image.
        """
        path = Path(image_path)
        image = load_image(path)
        return self.detect(image, image_name=path.stem)

    def process_directory(
        self,
        input_dir: Path | str,
        output_dir: Path | str | None = None,
    ) -> BatchDetectionResult:
        """Process all images in a directory.

        Args:
            input_dir: Directory containing input images.
            output_dir: Optional directory for saving intermediate results.

        Returns:
            BatchDetectionResult with results for all images.
        """
        input_dir = Path(input_dir)
        batch_result = BatchDetectionResult()

        images = list_images(input_dir)
        if not images:
            logger.warning("No images found in %s", input_dir)
            return batch_result

        logger.info("Processing %d images from %s", len(images), input_dir)

        for image_path in images:
            try:
                result = self.detect_from_path(image_path)
                batch_result.results.append(result)

                # Save intermediate images if output_dir specified
                if output_dir is not None and self.save_intermediate:
                    self._save_intermediate_images(result, Path(output_dir))

            except Exception as e:
                logger.error("Failed to process %s: %s", image_path, e)

        logger.info(
            "Processed %d images, detected %d total objects",
            batch_result.image_count,
            batch_result.total_objects,
        )
        return batch_result

    def _save_intermediate_images(
        self,
        result: DetectionResult,
        output_dir: Path,
    ) -> None:
        """Save intermediate processing images.

        Args:
            result: Detection result containing processing steps.
            output_dir: Base output directory.
        """
        image_dir = output_dir / result.image_name

        for step_name, image in result.processing_steps.items():
            output_path = image_dir / f"{step_name}.png"
            save_image(image, output_path)
            logger.debug("Saved %s", output_path)
