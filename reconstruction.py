"""Candidate fragment matching utilities for FragmentFusion AI.

This module ranks pairs of fragment photographs using simple visual
descriptors. It is a research prototype: a high score is only a candidate
for human review, not proof that two fragments physically fit.
"""

from dataclasses import asdict
from itertools import combinations
from typing import Dict, List

import cv2
import numpy as np

from image_processing import (
    create_foreground_mask,
    find_largest_contour,
    read_image,
)


def _describe_fragment(image_path: str) -> Dict[str, object]:
    image = read_image(image_path)
    mask = create_foreground_mask(image)
    contour = find_largest_contour(mask)

    if contour is None:
        raise ValueError(f"No foreground fragment found in {image_path}")

    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    x, y, width, height = cv2.boundingRect(contour)

    # Normalize the crop to a fixed size so descriptors are comparable.
    fragment_mask = mask[y:y + height, x:x + width]
    if fragment_mask.size == 0:
        raise ValueError(f"Could not extract fragment mask from {image_path}")

    normalized = cv2.resize(fragment_mask, (128, 128), interpolation=cv2.INTER_AREA)
    normalized = (normalized > 127).astype(np.uint8) * 255

    # Hu moments provide scale/rotation/translation-invariant shape descriptors.
    moments = cv2.moments(normalized)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)

    # A compact radial profile gives another coarse outline descriptor.
    ys, xs = np.where(normalized > 0)
    if len(xs) == 0:
        raise ValueError(f"Empty fragment mask in {image_path}")
    center_x, center_y = float(xs.mean()), float(ys.mean())
    distances = np.sqrt((xs - center_x) ** 2 + (ys - center_y) ** 2)
    max_distance = max(float(distances.max()), 1.0)
    histogram, _ = np.histogram(
        distances / max_distance, bins=24, range=(0.0, 1.0), density=True
    )
    histogram = np.nan_to_num(histogram, nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "path": image_path,
        "area": area,
        "perimeter": perimeter,
        "solidity": area / hull_area if hull_area > 0 else 0.0,
        "aspect_ratio": width / height if height else 0.0,
        "hu": hu_log.astype(float),
        "radial": histogram.astype(float),
    }


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator < 1e-12:
        return 0.0
    similarity = float(np.dot(a, b) / denominator)
    return max(0.0, min(1.0, (similarity + 1.0) / 2.0))


def compare_fragments(path_a: str, path_b: str) -> Dict[str, object]:
    """Return an explainable similarity score for a pair of fragment images."""
    first = _describe_fragment(path_a)
    second = _describe_fragment(path_b)

    hu_similarity = _cosine_similarity(first["hu"], second["hu"])
    radial_similarity = _cosine_similarity(first["radial"], second["radial"])

    # Similar overall shape can be useful, but is not sufficient to establish a fit.
    shape_score = 0.55 * hu_similarity + 0.45 * radial_similarity

    return {
        "fragment_a": path_a,
        "fragment_b": path_b,
        "similarity_score": round(shape_score * 100.0, 2),
        "hu_similarity": round(hu_similarity * 100.0, 2),
        "radial_similarity": round(radial_similarity * 100.0, 2),
        "interpretation": (
            "Higher visual shape similarity; inspect manually."
            if shape_score >= 0.7
            else "Weak or uncertain visual shape similarity."
        ),
        "warning": (
            "This score compares coarse shape descriptors only. It does not "
            "check complementary break edges, material, depth, or 3D geometry."
        ),
    }


def rank_fragment_pairs(image_paths: List[str]) -> List[Dict[str, object]]:
    """Compare every unique image pair and return highest scores first."""
    if len(image_paths) < 2:
        raise ValueError("Provide at least two fragment image paths.")

    ranked = []
    for path_a, path_b in combinations(image_paths, 2):
        try:
            ranked.append(compare_fragments(path_a, path_b))
        except (ValueError, cv2.error) as exc:
            ranked.append({
                "fragment_a": path_a,
                "fragment_b": path_b,
                "similarity_score": 0.0,
                "error": str(exc),
            })

    return sorted(
        ranked,
        key=lambda item: item.get("similarity_score", 0.0),
        reverse=True,
    )
