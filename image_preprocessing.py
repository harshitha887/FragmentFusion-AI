
import cv2


def preprocess_image(image_path):
    """Prepare an image for fragment detection."""

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to load image.")

    # Resize image
    resized = cv2.resize(image, (512, 512))

    # Convert to grayscale
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Remove noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Detect edges
    edges = cv2.Canny(blurred, 50, 150)

    return {
        "original": resized,
        "grayscale": gray,
        "blurred": blurred,
        "edges": edges
    }
