
import cv2
import numpy as np
from image_preprocessing import preprocess_image


def test_preprocess_image(tmp_path):
    # Create a sample image
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    image[50:150, 50:150] = (255, 255, 255)

    image_path = str(tmp_path / "sample.png")
    cv2.imwrite(image_path, image)

    result = preprocess_image(image_path)

    assert result["original"].shape == (512, 512, 3)
    assert result["grayscale"].shape == (512, 512)
    assert result["blurred"].shape == (512, 512)
    assert result["edges"].shape == (512, 512)
