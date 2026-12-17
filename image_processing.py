"""Image-processing utilities for FragmentFusion AI.

This module provides basic, explainable image processing for photographs of
individual broken-object fragments. It does not perform physical or 3D
reconstruction.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class FragmentFeatures:
    """Simple measurements extracted from the largest foreground contour."""

    area: float
    perimeter: float
    solidity: float
    aspect_ratio: float
    bounding_box: Tuple[int, int, int, int]


def read_image(image_path: str) -> np.ndarray:
    """Read an image from disk and return it in BGR color format."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    return image


def create_foreground_mask(image: np.ndarray) -> np.ndarray:
    """Create a foreground mask using blur and Otsu thresholding.

    The threshold polarity with the largest non-border contour is selected.
    For best results, photograph one fragment against a plain contrasting
    background with the camera directly above it.
    """
    if image is None or image.size == 0:
        raise ValueError("The supplied image is empty.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, normal = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    _, inverted = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    def score(mask: np.ndarray) -> float:
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return 0.0
        height, width = mask.shape
        best = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(best)
        touches_border = x == 0 or y == 0 or x + w >= width or y + h >= height
        area = float(cv2.contourArea(best))
        return area * (0.25 if touches_border else 1.0)

    return normal if score(normal) >= score(inverted) else inverted


def find_largest_contour(mask: np.ndarray) -> Optional[np.ndarray]:
    """Return the largest external contour, or None if no contour exists."""
    contours, _ = cv2.findContours(
        mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def extract_fragment_features(image: np.ndarray) -> FragmentFeatures:
    """Calculate basic geometric features for the largest detected contour."""
    mask = create_foreground_mask(image)
    contour = find_largest_contour(mask)

    if contour is None:
        raise ValueError("No fragment contour detected. Try a clearer image.")

    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, width, height = cv2.boundingRect(contour)
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))

    solidity = area / hull_area if hull_area > 0 else 0.0
    aspect_ratio = width / height if height > 0 else 0.0

    return FragmentFeatures(
        area=round(area, 2),
        perimeter=round(perimeter, 2),
        solidity=round(solidity, 4),
        aspect_ratio=round(aspect_ratio, 4),
        bounding_box=(x, y, width, height),
    )


def draw_fragment_outline(
    image: np.ndarray, output_path: str
) -> str:
    """Save a copy of the image with the detected contour and box outlined."""
    mask = create_foreground_mask(image)
    contour = find_largest_contour(mask)

    if contour is None:
        raise ValueError("Cannot draw outline because no contour was detected.")

    result = image.copy()
    cv2.drawContours(result, [contour], -1, (40, 190, 70), 3)

    x, y, width, height = cv2.boundingRect(contour)
    cv2.rectangle(
        result, (x, y), (x + width, y + height), (230, 120, 20), 2
    )

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(destination), result):
        raise ValueError(f"Could not save processed image: {output_path}")

    return str(destination)


def analyze_fragment(image_path: str) -> FragmentFeatures:
    """Convenience function: load an image and extract its basic features."""
    image = read_image(image_path)
    return extract_fragment_features(image)
