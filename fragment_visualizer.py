
import cv2


def visualize_fragment(image_path, output_path):
    """Detect and highlight the fragment boundary."""

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to load image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    result = image.copy()

    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(result, [largest], -1, (0, 255, 0), 2)

    cv2.imwrite(output_path, result)

    return output_path
