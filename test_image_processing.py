import unittest

import cv2
import numpy as np

from image_processing import (
    create_foreground_mask,
    extract_fragment_features,
    find_largest_contour,
)


class ImageProcessingTests(unittest.TestCase):
    def make_test_image(self):
        image = np.full((240, 240, 3), 245, dtype=np.uint8)
        points = np.array(
            [[65, 55], [170, 75], [145, 180], [80, 160]],
            dtype=np.int32,
        )
        cv2.fillPoly(image, [points], (35, 35, 35))
        return image

    def test_mask_is_created(self):
        mask = create_foreground_mask(self.make_test_image())
        self.assertEqual(mask.shape, (240, 240))
        self.assertTrue(set(np.unique(mask)).issubset({0, 255}))

    def test_largest_contour_is_found(self):
        mask = create_foreground_mask(self.make_test_image())
        contour = find_largest_contour(mask)
        self.assertIsNotNone(contour)
        self.assertGreater(cv2.contourArea(contour), 100)

    def test_features_have_valid_values(self):
        features = extract_fragment_features(self.make_test_image())
        self.assertGreater(features.area, 0)
        self.assertGreater(features.perimeter, 0)
        self.assertGreaterEqual(features.solidity, 0)
        self.assertLessEqual(features.solidity, 1.01)
        self.assertGreater(features.aspect_ratio, 0)


if __name__ == "__main__":
    unittest.main()
