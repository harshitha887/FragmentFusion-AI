
from fragment_matcher import calculate_similarity, match_fragments


def test_identical_fragments():
    fragment1 = {
        "area": 100,
        "perimeter": 50,
        "aspect_ratio": 1.5
    }

    fragment2 = {
        "area": 100,
        "perimeter": 50,
        "aspect_ratio": 1.5
    }

    assert calculate_similarity(fragment1, fragment2) == 100.0


def test_different_fragments():
    fragment1 = {
        "area": 100,
        "perimeter": 50,
        "aspect_ratio": 1.5
    }

    fragment2 = {
        "area": 200,
        "perimeter": 100,
        "aspect_ratio": 2.0
    }

    score = calculate_similarity(fragment1, fragment2)

    assert 0 <= score <= 100


def test_match_fragments():
    fragments = [
        {"area": 100, "perimeter": 50, "aspect_ratio": 1.5},
        {"area": 100, "perimeter": 50, "aspect_ratio": 1.5},
        {"area": 200, "perimeter": 100, "aspect_ratio": 2.0}
    ]

    results = match_fragments(fragments)

    assert len(results) == 3
    assert results[0]["similarity"] == 100.0
