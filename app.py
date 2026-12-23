
import os
import uuid
from pathlib import Path

import cv2
from flask import (
    Flask, request, redirect, url_for,
    render_template_string, send_from_directory, flash
)
from werkzeug.utils import secure_filename

from fragment_matcher import match_fragments
from fragment_shape_matcher import rank_shape_matches

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "results"

UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "development-key")
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">

<title>FragmentFusion AI</title>

<style>
* {
    box-sizing: border-box;
}

body {
    margin: 0;
    font-family: Arial, sans-serif;
    background: #f3f5f9;
    color: #172033;
}

header {
    background: #18243b;
    color: white;
    padding: 26px 7%;
}

header h1 {
    margin: 0 0 8px;
}

main {
    max-width: 1050px;
    margin: 28px auto;
    padding: 0 18px;
}

.panel {
    background: white;
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 20px;
    box-shadow: 0 4px 18px #17203312;
}

.hint {
    color: #5c667a;
    line-height: 1.6;
}

input[type="file"] {
    display: block;
    width: 100%;
    padding: 14px;
    border: 2px dashed #315de8;
    border-radius: 8px;
    background: #f8faff;
}

button {
    background: #315de8;
    color: white;
    border: 0;
    border-radius: 8px;
    padding: 12px 18px;
    font-weight: bold;
    cursor: pointer;
}

button:disabled {
    background: #9aa8c9;
    cursor: not-allowed;
}

.grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 16px;
}

.item {
    border: 1px solid #e2e7f0;
    border-radius: 10px;
    padding: 12px;
}

.item img {
    width: 100%;
    height: 190px;
    object-fit: contain;
    background: #f5f6f8;
}

.metric {
    font-size: 14px;
    line-height: 1.7;
}

.flash {
    padding: 12px;
    background: #fff1d6;
    border-radius: 8px;
    margin: 10px 0;
}

#selectionCount {
    color: #315de8;
    font-weight: bold;
}

table {
    width: 100%;
    border-collapse: collapse;
}

th, td {
    padding: 10px;
    border-bottom: 1px solid #e2e7f0;
    text-align: left;
}

footer {
    text-align: center;
    color: #778197;
    padding: 20px;
}
</style>
</head>

<body>

<header>
<h1>FragmentFusion AI</h1>
<p>Intelligent Broken-Object Fragment Analysis</p>
</header>

<main>

<section class="panel">

<h2>Upload fragment photographs</h2>

<p class="hint">
Upload two or more photographs of individual fragments.
Use clear photographs with a plain contrasting background.
</p>

{% with messages = get_flashed_messages() %}
{% for message in messages %}
<div class="flash">{{ message }}</div>
{% endfor %}
{% endwith %}

<form method="POST"
action="{{ url_for('analyze') }}"
enctype="multipart/form-data">

<input
type="file"
id="images"
name="images"
accept=".png,.jpg,.jpeg,.bmp,.webp"
multiple
required
>

<p id="selectionCount">
Please select at least two photographs.
</p>

<button type="submit" id="analyzeButton" disabled>
Analyze fragments
</button>

</form>

</section>

{% if results %}

<section class="panel">

<h2>Fragment analysis results</h2>

<div class="grid">

{% for item in results %}

<article class="item">

<img
src="{{ url_for('result_file', filename=item.image) }}"
alt="Analyzed fragment"
>

<p><strong>{{ item.name }}</strong></p>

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

<h2>Geometric similarity comparison</h2>

{% if matching_results %}

<table>
<tr>
<th>Fragment 1</th>
<th>Fragment 2</th>
<th>Similarity</th>
</tr>

{% for match in matching_results %}
<tr>
<td>{{ match.fragment_1 }}</td>
<td>{{ match.fragment_2 }}</td>
<td>{{ match.similarity }}%</td>
</tr>
{% endfor %}

</table>

{% else %}
<p>No geometric matches available.</p>
{% endif %}

<p class="hint">
This score compares area, perimeter and aspect ratio.
</p>

</section>

<section class="panel">

<h2>Fragment boundary shape matching</h2>

{% if shape_results %}

<table>
<tr>
<th>Fragment 1</th>
<th>Fragment 2</th>
<th>Shape distance</th>
</tr>

{% for match in shape_results %}
<tr>
<td>{{ match.fragment_1 }}</td>
<td>{{ match.fragment_2 }}</td>
<td>{{ match.shape_distance }}</td>
</tr>
{% endfor %}

</table>

<p class="hint">
A smaller shape distance indicates more similar
contour shapes using Hu-moment comparison.
</p>

{% else %}

<p>No shape comparisons available.</p>

{% endif %}

</section>

{% endif %}

<section class="panel">

<h2>About FragmentFusion AI</h2>

<p class="hint">
FragmentFusion AI analyzes photographs of broken objects.
It extracts geometric measurements and compares fragment
boundaries using image processing and shape-matching algorithms.
</p>

<p class="hint">
Shape similarity is a preliminary comparison.
It does not prove that fragments physically fit together.
</p>

</section>

</main>

<footer>
FragmentFusion AI | MCA Project Prototype
</footer>

<script>

const imageInput = document.getElementById("images");
const selectionCount = document.getElementById("selectionCount");
const analyzeButton = document.getElementById("analyzeButton");

imageInput.addEventListener("change", function() {

    const count = this.files.length;

    if (count < 2) {
        selectionCount.textContent =
            "Please select at least two photographs.";
        analyzeButton.disabled = true;
    } else if (count > 10) {
        selectionCount.textContent =
            "Maximum 10 photographs allowed.";
        analyzeButton.disabled = true;
    } else {
        selectionCount.textContent =
            count + " photographs selected. Ready to analyze.";
        analyzeButton.disabled = false;
    }

});

</script>

</body>
</html>
"""


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def analyze_image(path, original_name):

    image = cv2.imread(str(path))

    if image is None:
        raise ValueError("Unable to read uploaded image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, mask_a = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    _, mask_b = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    def largest_contour(mask):

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return None

        return max(contours, key=cv2.contourArea)

    candidates = [
        c for c in (
            largest_contour(mask_a),
            largest_contour(mask_b)
        )
        if c is not None
    ]

    if not candidates:
        raise ValueError("No fragment boundary detected.")

    contour = max(candidates, key=cv2.contourArea)

    # Keep the contour for shape comparison.
    shape_contour = contour.copy()

    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))

    x, y, w, h = cv2.boundingRect(contour)

    hull_area = float(
        cv2.contourArea(cv2.convexHull(contour))
    )

    solidity = area / hull_area if hull_area > 0 else 0.0
    aspect_ratio = w / h if h > 0 else 0.0

    output = image.copy()

    cv2.drawContours(
        output, [contour], -1, (40, 190, 70), 3
    )

    cv2.rectangle(
        output,
        (x, y),
        (x + w, y + h),
        (230, 120, 20),
        2
    )

    output_name = f"{uuid.uuid4().hex}.jpg"
    output_path = RESULT_DIR / output_name

    if not cv2.imwrite(str(output_path), output):
        raise ValueError("Could not save analysis image.")

    return {
        "name": original_name,
        "image": output_name,
        "area": round(area, 2),
        "perimeter": round(perimeter, 2),
        "solidity": round(solidity, 3),
        "aspect_ratio": round(aspect_ratio, 3),
        "_contour": shape_contour
    }


@app.route("/", methods=["GET"])
def home():

    return render_template_string(
        PAGE,
        results=None,
        matching_results=None,
        shape_results=None
    )


@app.route("/analyze", methods=["POST"])
def analyze():

    files = request.files.getlist("images")

    valid_files = [
        f for f in files
        if f and f.filename and allowed_file(f.filename)
    ]

    if len(valid_files) < 2:
        flash("Please upload at least two supported images.")
        return redirect(url_for("home"))

    if len(valid_files) > 10:
        flash("Please upload a maximum of 10 images.")
        return redirect(url_for("home"))

    results = []

    for uploaded in valid_files:

        safe_name = (
            secure_filename(uploaded.filename)
            or "fragment-image"
        )

        saved_name = f"{uuid.uuid4().hex}_{safe_name}"
        saved_path = UPLOAD_DIR / saved_name

        uploaded.save(saved_path)

        try:
            results.append(
                analyze_image(saved_path, safe_name)
            )
        except ValueError as exc:
            flash(f"{safe_name}: {exc}")

    if len(results) < 2:
        flash("At least two images must be successfully analyzed.")
        return redirect(url_for("home"))

    # Geometric measurements comparison.
    features = [
        {
            "area": item["area"],
            "perimeter": item["perimeter"],
            "aspect_ratio": item["aspect_ratio"]
        }
        for item in results
    ]

    matching_results = match_fragments(features)

    # Actual contour shape comparison.
    contours = [
        item["_contour"] for item in results
    ]

    shape_results = rank_shape_matches(contours)

    # Remove internal contour data before sending results to HTML.
    display_results = [
        {key: value for key, value in item.items()
         if key != "_contour"}
        for item in results
    ]

    return render_template_string(
        PAGE,
        results=display_results,
        matching_results=matching_results,
        shape_results=shape_results
    )


@app.route("/results/<path:filename>")
def result_file(filename):

    return send_from_directory(RESULT_DIR, filename)


@app.errorhandler(413)
def too_large(_error):

    return "Upload too large. Keep uploads under 12 MB.", 413


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
