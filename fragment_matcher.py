
import math


def calculate_similarity(fragment1, fragment2):
    """
    Compare two fragments using area, perimeter,
    and aspect ratio.
    """

    features = ["area", "perimeter", "aspect_ratio"]

    scores = []

    for feature in features:
        value1 = fragment1.get(feature, 0)
        value2 = fragment2.get(feature, 0)

        if value1 <= 0 or value2 <= 0:
            continue

        difference = abs(value1 - value2)
        maximum = max(value1, value2)

        similarity = 1 - (difference / maximum)
        scores.append(similarity)

    if not scores:
        return 0.0

    return round(sum(scores) / len(scores) * 100, 2)


def match_fragments(fragment_list):
    """Rank fragment pairs by feature similarity."""

    results = []

    for i in range(len(fragment_list)):
        for j in range(i + 1, len(fragment_list)):
            score = calculate_similarity(
                fragment_list[i],
                fragment_list[j]
            )

            results.append({
                "fragment_1": i + 1,
                "fragment_2": j + 1,
                "similarity": score
            })

    return sorted(
        results,
        key=lambda item: item["similarity"],
        reverse=True
    )
