import os
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, request, redirect, url_for, render_template_string, send_from_directory, flash
from werkzeug.utils import secure_filename
from fragment_matcher import match_fragments

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "results"
UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-development-key")
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024  # 12 MB per request


PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>FragmentFusion AI</title>
  <style>
    *{box-sizing:border-box} body{margin:0;font-family:Arial,sans-serif;background:#f3f5f9;color:#172033}
    header{background:#18243b;color:white;padding:26px 7%}
    header h1{margin:0 0 8px;font-size:28px} header p{margin:0;color:#d7e0f1}
    main{max-width:1050px;margin:28px auto;padding:0 18px}
    .panel{background:white;border-radius:14px;padding:22px;margin-bottom:20px;box-shadow:0 4px 18px #17203312}
    h2{margin-top:0}.hint{color:#5c667a;line-height:1.5}
    input[type=file]{display:block;margin:16px 0}
    button{background:#315de8;color:white;border:0;border-radius:8px;padding:12px 18px;font-weight:bold;cursor:pointer}
    button:hover{background:#2449c6}.flash{padding:12px;background:#fff1d6;border-radius:8px;margin:10px 0}
    .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px}
    .item{border:1px solid #e2e7f0;border-radius:10px;padding:12px;overflow:hidden}
    .item img{width:100%;height:190px;object-fit:contain;background:#f5f6f8;border-radius:7px}
    .metric{font-size:14px;color:#46536a;line-height:1.6}
    .tag{display:inline-block;background:#e9efff;color:#2449b8;padding:5px 9px;border-radius:20px;font-size:12px}
    footer{text-align:center;color:#778197;padding:20px;font-size:13px}
  </style>
</head>
<body>
<header>
  <h1>FragmentFusion AI</h1>
  <p>Broken-object fragment analysis and visual comparison — prototype</p>
</header>
<main>
  <section class="panel">
    <h2>Upload fragment photographs</h2>
    <p class="hint">Upload two or more clear photographs of individual fragments, preferably taken from above on a plain contrasting background. This prototype extracts basic image and contour measurements. It does not yet perform verified 3D reconstruction.</p>
    {% with messages = get_flashed_messages() %}
      {% for message in messages %}<div class="flash">{{ message }}</div>{% endfor %}
    {% endwith %}
    <form method="post" action="{{ url_for('analyze') }}" enctype="multipart/form-data">
      <input type="file" name="images" accept=".png,.jpg,.jpeg,.bmp,.webp" multiple required>
      <button type="submit">Analyze fragments</button>
    </form>
  </section>

  {% if results %}
  <section class="panel">
    <h2>Analysis results</h2>
    <p class="hint">Largest detected contour and simple shape measurements for each uploaded image.</p>
    <div class="grid">
      {% for item in results %}
      <article class="item">
        <img src="{{ url_for('result_file', filename=item.image) }}" alt="Analyzed fragment">
        <p><strong>{{ item.name }}</strong></p>
        <span class="tag">Contour analysis</span>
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
  {% endif %}
  <section class="panel">
    <h2>Project status</h2>
    <p class="hint">This is the first working image-processing prototype. Later modules can add fragment-edge matching, learned feature extraction, candidate arrangement ranking, evaluation datasets, and downloadable reports.</p>
  </section>
</main>
<footer>FragmentFusion AI · MCA project prototype</footer>
</body>
</html>
"""


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def analyze_image(path, original_name):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("The uploaded file could not be read as an image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Otsu thresholding; invert when the foreground is likely darker than the background.
    _, mask_a = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask_b = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    def largest_contour(mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        return max(contours, key=cv2.contourArea)

    contour_a = largest_contour(mask_a)
    contour_b = largest_contour(mask_b)
    candidates = [c for c in (contour_a, contour_b) if c is not None]
    if not candidates:
        raise ValueError("No clear fragment contour was detected. Try a sharper image with a plain background.")

    contour = max(candidates, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, w, h = cv2.boundingRect(contour)
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = area / hull_area if hull_area > 0 else 0.0
    aspect_ratio = w / h if h > 0 else 0.0

    output = image.copy()
    cv2.drawContours(output, [contour], -1, (40, 190, 70), 3)
    cv2.rectangle(output, (x, y), (x + w, y + h), (230, 120, 20), 2)

    output_name = f"{uuid.uuid4().hex}.jpg"
    output_path = RESULT_DIR / output_name
    if not cv2.imwrite(str(output_path), output):
        raise ValueError("Could not save the analysis image.")

    return {
        "name": original_name,
        "image": output_name,
        "area": round(area, 2),
        "perimeter": round(perimeter, 2),
        "solidity": round(solidity, 3),
        "aspect_ratio": round(aspect_ratio, 3),
    }


@app.route("/", methods=["GET"])
def home():
    return render_template_string(PAGE, results=None)


@app.route("/analyze", methods=["POST"])
def analyze():
    files = request.files.getlist("images")
    valid_files = [f for f in files if f and f.filename and allowed_file(f.filename)]
    if len(valid_files) < 2:
        flash("Please select at least two supported image files (PNG, JPG, JPEG, BMP or WEBP).")
        return redirect(url_for("home"))

    results = []
    for uploaded in valid_files[:10]:
        safe_name = secure_filename(uploaded.filename) or "fragment-image"
        saved_name = f"{uuid.uuid4().hex}_{safe_name}"
        saved_path = UPLOAD_DIR / saved_name
        uploaded.save(saved_path)
        try:
            results.append(analyze_image(saved_path, safe_name))
        except ValueError as exc:
            flash(f"{safe_name}: {exc}")

    if not results:
        return redirect(url_for("home"))
    return render_template_string(PAGE, results=results)


@app.route("/results/<path:filename>")
def result_file(filename):
    return send_from_directory(RESULT_DIR, filename)


@app.errorhandler(413)
def too_large(_error):
    return "Upload too large. Please keep the total request under 12 MB.", 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
