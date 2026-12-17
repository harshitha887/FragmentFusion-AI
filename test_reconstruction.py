import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from reconstruction import compare_fragments, rank_fragment_pairs


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.paths = []
        shapes = [
            np.array([[45, 35], [175, 55], [145, 180], [70, 155]], dtype=np.int32),
            np.array([[55, 45], [165, 65], [140, 170], [75, 150]], dtype=np.int32),
            np.array([[45, 45], [190, 45], [190, 185], [45, 185]], dtype=np.int32),
        ]
        for index, points in enumerate(shapes):
            image = np.full((230, 230, 3), 245, dtype=np.uint8)
            cv2.fillPoly(image, [points], (30, 30, 30))
            path = Path(self.temp_dir.name) / f"fragment_{index}.png"
            self.assertTrue(cv2.imwrite(str(path), image))
            self.paths.append(str(path))

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_pair_comparison_returns_score(self):
        result = compare_fragments(self.paths[0], self.paths[1])
        self.assertIn("similarity_score", result)
        self.assertGreaterEqual(result["similarity_score"], 0)
        self.assertLessEqual(result["similarity_score"], 100)

    def test_pairs_are_ranked(self):
        results = rank_fragment_pairs(self.paths)
        self.assertEqual(len(results), 3)
        scores = [item["similarity_score"] for item in results]
        self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main()
