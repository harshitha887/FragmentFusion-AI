
import os
import uuid
from pathlib import Path

import cv2
import numpy as np

from flask import (
    Flask, request, render_template_string,
    send_from_directory, flash, redirect, url_for
)
from werkzeug.utils import secure_filename


# --------------------------------------------------
# APPLICATION SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "results"

UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "fragmentfusion-secret")

app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024


# --------------------------------------------------
# IMAGE UTILITIES
# --------------------------------------------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def save_upload(file):
    extension = Path(secure_filename(file.filename)).suffix.lower()

    if extension not in {
        ".png", ".jpg", ".jpeg", ".bmp", ".webp"
    }:
        raise ValueError("Unsupported image format.")

    filename = f"{uuid.uuid4().hex}{extension}"
    path = UPLOAD_DIR / filename
    file.save(path)

    return filename, path


def read_image(path):
    image = cv2.imread(str(path))

    if image is None:
        raise ValueError("Could not read the uploaded image.")

    return image


def image_metrics(image):
    """Extract basic object measurements from an image."""

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, threshold = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        threshold,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return {
            "area": 0,
            "perimeter": 0,
            "solidity": 0,
            "aspect_ratio": 0
        }

    contour = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    solidity = area / hull_area if hull_area else 0

    x, y, width, height = cv2.boundingRect(contour)
    aspect_ratio = width / height if height else 0

    return {
        "area": round(area, 2),
        "perimeter": round(perimeter, 2),
        "solidity": round(solidity, 4),
        "aspect_ratio": round(aspect_ratio, 4)
    }


# --------------------------------------------------
# ORIGINAL AND BROKEN IMAGE COMPARISON
# --------------------------------------------------

def compare_original_and_broken(original, broken, output_prefix):
    """
    Align the broken photograph to the original photograph
    using ORB feature matching and create comparison images.
    """

    original_gray = cv2.cvtColor(
        original, cv2.COLOR_BGR2GRAY
    )

    broken_gray = cv2.cvtColor(
        broken, cv2.COLOR_BGR2GRAY
    )

    # Detect image features
    orb = cv2.ORB_create(nfeatures=3000)

    key1, desc1 = orb.detectAndCompute(original_gray, None)
    key2, desc2 = orb.detectAndCompute(broken_gray, None)

    aligned = cv2.resize(
        broken,
        (original.shape[1], original.shape[0])
    )

    alignment_status = "Size-adjusted comparison only"
    good_matches_count = 0

    if desc1 is not None and desc2 is not None:
        matcher = cv2.BFMatcher(
            cv2.NORM_HAMMING,
            crossCheck=True
        )

        matches = matcher.match(desc1, desc2)
        matches = sorted(matches, key=lambda item: item.distance)

        good_matches = matches[:min(150, len(matches))]
        good_matches_count = len(good_matches)

        if len(good_matches) >= 8:
            points1 = np.float32([
                key1[m.queryIdx].pt for m in good_matches
            ]).reshape(-1, 1, 2)

            points2 = np.float32([
                key2[m.trainIdx].pt for m in good_matches
            ]).reshape(-1, 1, 2)

            matrix, inliers = cv2.findHomography(
                points2,
                points1,
                cv2.RANSAC,
                5.0
            )

            if matrix is not None:
                aligned = cv2.warpPerspective(
                    broken,
                    matrix,
                    (original.shape[1], original.shape[0])
                )

                alignment_status = "Feature-based alignment completed"

    # Side-by-side comparison
    side_by_side = np.hstack((original, aligned))

    # Transparent overlay
    overlay = cv2.addWeighted(
        original, 0.5,
        aligned, 0.5,
        0
    )

    # Difference image
    difference = cv2.absdiff(original, aligned)

    difference_gray = cv2.cvtColor(
        difference, cv2.COLOR_BGR2GRAY
    )

    _, difference_highlight = cv2.threshold(
        difference_gray,
        30,
        255,
        cv2.THRESH_BINARY
    )

    # Save results
    output_files = {}

    images = {
        "side_by_side": side_by_side,
        "overlay": overlay,
        "difference": difference,
        "highlight": difference_highlight
    }

    for name, image in images.items():
        filename = f"{output_prefix}_{name}.png"
        path = RESULT_DIR / filename

        success = cv2.imwrite(str(path), image)

        if not success:
            raise ValueError("Could not save comparison result.")

        output_files[name] = filename

    return output_files, alignment_status, good_matches_count


# --------------------------------------------------
# FRAGMENT SHAPE COMPARISON
# --------------------------------------------------

def compare_fragment_shapes(contours):
    matches = []

    for i in range(len(contours)):
        for j in range(i + 1, len(contours)):
            distance = cv2.matchShapes(
                contours[i],
                contours[j],
                cv2.CONTOURS_MATCH_I1,
                0.0
            )

            matches.append({
                "fragment_1": i + 1,
                "fragment_2": j + 1,
                "distance": round(float(distance), 6)
            })

    return sorted(matches, key=lambda item: item["distance"])


def analyze_fragment(image, filename):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, threshold = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        threshold,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None, None

    contour = max(contours, key=cv2.contourArea)

    result_image = image.copy()

    cv2.drawContours(
        result_image, [contour], -1, (0, 255, 0), 3
    )

    x, y, width, height = cv2.boundingRect(contour)

    cv2.rectangle(
        result_image,
        (x, y),
        (x + width, y + height),
        (255, 0, 0),
        2
    )

    result_name = f"{uuid.uuid4().hex}_analyzed.png"

    cv2.imwrite(
        str(RESULT_DIR / result_name),
        result_image
    )

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    hull_area = cv2.contourArea(cv2.convexHull(contour))
    solidity = area / hull_area if hull_area else 0

    return {
        "name": filename,
        "image": result_name,
        "area": round(area, 2),
        "perimeter": round(perimeter, 2),
        "solidity": round(solidity, 4),
        "aspect_ratio": round(width / height, 4) if height else 0
    }, contour


# --------------------------------------------------
# WEBSITE DESIGN
# --------------------------------------------------

PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">

<title>FragmentFusion AI</title>

<style>
* { box-sizing: border-box; }

body {
    margin: 0;
    font-family: Arial, sans-serif;
    background: #f2f5fa;
    color: #172033;
}

header {
    background: #18243b;
    color: white;
    padding: 28px 7%;
}

header h1 { margin: 0 0 8px; }

main {
    max-width: 1100px;
    margin: 28px auto;
    padding: 0 18px;
}

.panel {
    background: white;
    padding: 24px;
    margin-bottom: 22px;
    border-radius: 14px;
    box-shadow: 0 4px 18px #17203312;
}

.hint {
    color: #5c667a;
    line-height: 1.6;
}

.upload-grid, .grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 18px;
}

.upload-box {
    border: 2px dashed #315de8;
    padding: 18px;
    border-radius: 10px;
    background: #f8faff;
}

input[type=file] {
    display: block;
    width: 100%;
    margin-top: 12px;
}

button {
    background: #315de8;
    color: white;
    border: 0;
    padding: 13px 20px;
    border-radius: 8px;
    font-weight: bold;
    cursor: pointer;
    margin-top: 18px;
}

button:disabled {
    background: #9aa8c9;
    cursor: not-allowed;
}

.item {
    border: 1px solid #e2e7f0;
    padding: 12px;
    border-radius: 10px;
    overflow: hidden;
}

.item img {
    width: 100%;
    max-height: 280px;
    object-fit: contain;
    background: #f5f6f8;
}

.metric {
    line-height: 1.8;
    font-size: 14px;
}

.flash {
    padding: 12px;
    background: #fff1d6;
    border-radius: 8px;
    margin: 10px 0;
}

table {
    width: 100%;
    border-collapse: collapse;
}

th, td {
    padding: 12px;
    border-bottom: 1px solid #e2e7f0;
    text-align: left;
}

footer {
    text-align: center;
    color: #778197;
    padding: 20px;
}

@media(max-width:600px) {
    main { padding: 0 10px; }
    .panel { padding: 16px; }
}
</style>
</head>

<body>

<header>
    <h1>FragmentFusion AI</h1>
    <p>Intelligent Broken-Object Analysis and Comparison System</p>
</header>

<main>

{% with messages = get_flashed_messages() %}
{% for message in messages %}
<div class="flash">{{ message }}</div>
{% endfor %}
{% endwith %}

<section class="panel">
    <h2>1. Original and Broken Object Comparison</h2>

    <p class="hint">
        Upload a photograph of the original unbroken object and
        another photograph of the same object after it has broken.
        Both photographs will be compared in one analysis.
    </p>

    <form method="POST"
          action="{{ url_for('compare') }}"
          enctype="multipart/form-data">

        <div class="upload-grid">

            <div class="upload-box">
                <h3>Original Object Photo</h3>
                <input type="file"
                       name="original"
                       accept="image/*"
                       required>
            </div>

            <div class="upload-box">
                <h3>Broken Object Photo</h3>
                <input type="file"
                       name="broken"
                       accept="image/*"
                       required>
            </div>

        </div>

        <button type="submit">Compare Both Photos</button>
    </form>
</section>

{% if comparison %}
<section class="panel">
    <h2>2. Original and Broken Object Results</h2>

    <p><strong>Alignment status:</strong> {{ alignment_status }}</p>
    <p><strong>Feature matches:</strong> {{ match_count }}</p>

    <div class="grid">

        <article class="item">
            <h3>Original and Broken Together</h3>
            <img src="{{ url_for('result_file', filename=comparison.side_by_side) }}">
        </article>

        <article class="item">
            <h3>Overlay Comparison</h3>
            <img src="{{ url_for('result_file', filename=comparison.overlay) }}">
        </article>

        <article class="item">
            <h3>Difference Image</h3>
            <img src="{{ url_for('result_file', filename=comparison.difference) }}">
        </article>

        <article class="item">
            <h3>Highlighted Differences</h3>
            <img src="{{ url_for('result_file', filename=comparison.highlight) }}">
        </article>

    </div>

    <p class="hint">
        The difference image shows visual changes between the two
        photographs. Lighting, camera angle, shadows and object
        movement can also create differences.
    </p>
</section>
{% endif %}


<section class="panel">
    <h2>3. Multiple Fragment Analysis</h2>

    <p class="hint">
        Upload two or more individual fragment photographs to
        measure and compare their shapes.
    </p>

    <form method="POST"
          action="{{ url_for('analyze') }}"
          enctype="multipart/form-data">

        <input type="file"
               id="fragments"
               name="images"
               accept="image/*"
               multiple
               required>

        <p id="selectionCount">Select at least two photographs.</p>

        <button type="submit" id="analyzeButton" disabled>
            Analyze Fragments
        </button>
    </form>
</section>


{% if results %}
<section class="panel">
    <h2>4. Fragment Measurements</h2>

    <div class="grid">
    {% for item in results %}
        <article class="item">
            <img src="{{ url_for('result_file', filename=item.image) }}">

            <h3>{{ item.name }}</h3>

            <div class="metric">
                Area: {{ item.area }} px²<br>
                Perimeter: {{ item.perimeter }} px<br>
                Solidity: {{ item.solidity }}<br>
                Aspect ratio: {{ item.aspect_ratio }}
            </div>
        </article>
    {% endfor %}
    </div>
</section>

<section class="panel">
    <h2>5. Fragment Shape Matching</h2>

    {% if shape_matches %}
    <table>
        <tr>
            <th>Fragment 1</th>
            <th>Fragment 2</th>
            <th>Shape Distance</th>
        </tr>

        {% for match in shape_matches %}
        <tr>
            <td>{{ match.fragment_1 }}</td>
            <td>{{ match.fragment_2 }}</td>
            <td>{{ match.distance }}</td>
        </tr>
        {% endfor %}
    </table>

    <p class="hint">
        A smaller shape distance indicates more similar overall
        outlines. It does not prove that two broken edges fit.
    </p>

    {% else %}
    <p>No shape matches could be calculated.</p>
    {% endif %}
</section>
{% endif %}

</main>

<footer>
    FragmentFusion AI | Image Processing and Fragment Analysis
</footer>

<script>
const input = document.getElementById("fragments");

if (input) {
    input.addEventListener("change", function () {
        const count = input.files.length;

        document.getElementById("selectionCount").textContent =
            count + " photograph(s) selected.";

        document.getElementById("analyzeButton").disabled =
            count < 2;
    });
}
</script>

</body>
</html>
"""


# --------------------------------------------------
# WEBSITE ROUTES
# --------------------------------------------------

@app.route("/", methods=["GET"])
def home():
    return render_template_string(
        PAGE,
        comparison=None,
        alignment_status=None,
        match_count=0,
        results=None,
        shape_matches=None
    )


@app.route("/compare", methods=["POST"])
def compare():

    original_file = request.files.get("original")
    broken_file = request.files.get("broken")

    if (
        not original_file
        or not broken_file
        or not original_file.filename
        or not broken_file.filename
    ):
        flash("Please upload both photographs.")
        return redirect(url_for("home"))

    if not allowed_file(original_file.filename):
        flash("Invalid original photograph format.")
        return redirect(url_for("home"))

    if not allowed_file(broken_file.filename):
        flash("Invalid broken photograph format.")
        return redirect(url_for("home"))

    try:
        original_name, original_path = save_upload(original_file)
        broken_name, broken_path = save_upload(broken_file)

        original = read_image(original_path)
        broken = read_image(broken_path)

        prefix = uuid.uuid4().hex

        comparison, status, match_count = (
            compare_original_and_broken(
                original,
                broken,
                prefix
            )
        )

        return render_template_string(
            PAGE,
            comparison=comparison,
            alignment_status=status,
            match_count=match_count,
            results=None,
            shape_matches=None
        )

    except Exception as error:
        flash("Comparison error: " + str(error))
        return redirect(url_for("home"))


@app.route("/analyze", methods=["POST"])
def analyze():

    files = request.files.getlist("images")

    valid_files = [
        file for file in files
        if file and file.filename
    ]

    if len(valid_files) < 2:
        flash("Please select at least two fragment photographs.")
        return redirect(url_for("home"))

    if len(valid_files) > 10:
        flash("You can upload a maximum of 10 photographs.")
        return redirect(url_for("home"))

    results = []
    contours = []

    try:
        for file in valid_files:

            if not allowed_file(file.filename):
                continue

            original_name = secure_filename(file.filename)

            saved_name, saved_path = save_upload(file)

            image = read_image(saved_path)

            item, contour = analyze_fragment(
                image,
                original_name
            )

            if item is not None:
                results.append(item)
                contours.append(contour)

        if len(results) < 2:
            flash("Could not analyze enough valid photographs.")
            return redirect(url_for("home"))

        shape_matches = compare_fragment_shapes(contours)

        return render_template_string(
            PAGE,
            comparison=None,
            alignment_status=None,
            match_count=0,
            results=results,
            shape_matches=shape_matches
        )

    except Exception as error:
        flash("Fragment analysis error: " + str(error))
        return redirect(url_for("home"))


@app.route("/results/<path:filename>")
def result_file(filename):

    return send_from_directory(
        RESULT_DIR,
        filename
    )


@app.errorhandler(413)
def file_too_large(error):
    return "Upload limit exceeded. Maximum total upload size is 12 MB.", 413


# --------------------------------------------------
# START APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
