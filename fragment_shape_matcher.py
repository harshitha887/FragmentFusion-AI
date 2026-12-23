
import cv2


def compare_fragment_shapes(contour1, contour2):
    """
    Compare two fragment outlines using Hu-moment shape matching.

    Lower distance means more similar shapes.
    """

    if contour1 is None or contour2 is None:
        raise ValueError("Both fragment contours are required.")

    distance = cv2.matchShapes(
        contour1,
        contour2,
        cv2.CONTOURS_MATCH_I1,
        0.0
    )

    return round(float(distance), 6)


def rank_shape_matches(contours):
    """Rank all fragment pairs by outline similarity."""

    matches = []

    for i in range(len(contours)):
        for j in range(i + 1, len(contours)):
            distance = compare_fragment_shapes(
                contours[i],
                contours[j]
            )

            matches.append({
                "fragment_1": i + 1,
                "fragment_2": j + 1,
                "shape_distance": distance
            })

    return sorted(
        matches,
        key=lambda item: item["shape_distance"]
    )
