import base64
import binascii
import json
import os
import shutil
import subprocess
import time
from io import BytesIO
from pathlib import Path
from threading import Lock

from flask import Flask, Response, abort, jsonify, render_template_string, request, send_file, url_for

app = Flask(__name__)
ROOT = Path(__file__).resolve().parent
TEST_DIR = ROOT / "image_dataset" / "test"
MODEL_PATH = ROOT / "models" / "ari_harry_mlp.pth"
SCRIPTS = {
    "or": "001-or.py",
    "xor": "002-xor.py",
    "binary": "003-bin-classification.py",
}
LABELS = {"ari": "Ari", "harry": "Harry"}
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
model_lock = Lock()

HTML = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Your First Neural Network</title>
<style>
  * { box-sizing: border-box; }
  :root { color: #222922; background: #fbfaf7; font-family: system-ui, sans-serif; }
  * { scrollbar-width: none; }
  *::-webkit-scrollbar { display: none; }
  body { margin: 0; }
  main { max-width: 1060px; margin: auto; padding: 44px 28px 70px; }
  h1, h2 { font-family: Georgia, serif; font-weight: normal; }
  h1 { font-size: clamp(2.1rem, 5vw, 3.5rem); margin: 0 0 26px; letter-spacing: -.035em; }
  h2 { font-size: 1.75rem; margin: 0; }
  nav { display: flex; gap: 22px; overflow-x: auto; border-bottom: 1px solid #d7dcd2; }
  button { font: inherit; cursor: pointer; }
  nav button { white-space: nowrap; border: 0; border-bottom: 3px solid transparent; background: none;
    color: #444c44; padding: 12px 5px; font-weight: 650; }
  nav button[aria-pressed="true"] { border-color: #35634d; color: #254d3a; }
  nav button:disabled { cursor: wait; opacity: .65; }
  button:focus-visible { outline: 2px solid #487a60; outline-offset: 3px; }
  .console-head { display: flex; justify-content: space-between; align-items: baseline; gap: 12px;
    margin: 32px 0 10px; }
  #status { color: #4c6252; font-size: .9rem; text-align: right; }
  #logs { background: #16231d; color: #e7f1e8; font: .9rem/1.55 ui-monospace, Consolas, monospace;
    white-space: pre-wrap; overflow-wrap: anywhere; margin: 0; padding: 18px;
    height: clamp(225px, 38vh, 370px); overflow-y: auto; border-radius: 8px; }
  #gallery { margin-top: 34px; }
  #gallery h3 { font-size: 1rem; margin: 0 0 8px; }
  #gallery p { margin: 8px 0 20px; color: #444c44; }
  .gallery { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 24px; }
  .images { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
  .image { padding: 0; border: 1px solid #d7dcd2; background: #fff;
    border-radius: 5px; overflow: hidden; }
  .image[aria-pressed="true"] { outline: 3px solid #487a60; outline-offset: 2px; }
  .image img { display: block; width: 100%; aspect-ratio: 1; object-fit: contain; }
  #prediction { margin: 24px 0 0; min-height: 2em; font-size: 1.1rem; font-weight: 650; }
  #masking { margin-top: 48px; padding-top: 28px; border-top: 1px solid #d7dcd2; }
  #masking-help { margin: 8px 0 16px; color: #444c44; }
  .mask-tools { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 18px; }
  .mask-tools button { border: 1px solid #b9c7ba; border-radius: 5px; background: #fff; color: #254d3a; padding: 8px 12px; }
  .mask-tools button[aria-pressed="true"] { background: #35634d; border-color: #35634d; color: #fff; }
  .mask-tools button:disabled { cursor: wait; opacity: .65; }
  .mask-tools label { display: inline-flex; align-items: center; gap: 8px; color: #444c44; }
  .mask-tools input { accent-color: #35634d; }
  .mask-gallery { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 24px; }
  .mask-panel h3 { font-size: 1rem; margin: 0 0 8px; }
  .mask-images { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
  .mask-card { margin: 0; border: 1px solid #d7dcd2; border-radius: 5px; overflow: hidden; background: #fff; }
  .mask-card canvas { display: block; width: 100%; height: auto; cursor: crosshair; touch-action: none; }
  .mask-card figcaption { padding: 6px 7px; color: #4c6252; font-size: .78rem; }
  #mask-prediction { margin: 24px 0 0; min-height: 2em; font-size: 1.1rem; font-weight: 650; }
  @media (max-width: 620px) {
    main { padding: 26px 16px 45px; }
    nav { gap: 12px; }
    .gallery { grid-template-columns: 1fr; }
    .mask-gallery { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<main>
  <h1>Your First Neural Network</h1>
  <nav aria-label="Training demos">
    <button data-demo="or" aria-pressed="false">001 R</button>
    <button data-demo="xor" aria-pressed="false">002 XR</button>
    <button data-demo="binary" aria-pressed="false">003 Binary Classification</button>
  </nav>
  <div class="console-head">
    <h2>Training logs</h2>
    <div id="status" role="status">Ready</div>
  </div>
  <pre id="logs" role="log" aria-live="off" tabindex="0">Select a demo to start training.</pre>
  <section id="gallery" hidden>
    <h2>Test images</h2>
    <p id="gallery-help">Select an image to run inference.</p>
    <div class="gallery" id="image-groups"></div>
    <div id="prediction" role="status"></div>
    <section id="masking" hidden>
      <h2>Masking</h2>
      <p id="masking-help">Choose a tool, draw over any image, and inference will run on the edited image.</p>
      <div class="mask-tools" role="toolbar" aria-label="Mask drawing tools">
        <button id="circle-tool" type="button" aria-pressed="true">Black filled circle</button>
        <button id="freehand-tool" type="button" aria-pressed="false">Freehand</button>
        <label>Brush size <input id="brush-size" type="range" min="4" max="48" value="20"></label>
        <button id="clear-mask" type="button">Clear drawings</button>
      </div>
      <div class="mask-gallery" id="mask-groups"></div>
      <div id="mask-prediction" role="status"></div>
    </section>
  </section>
</main>
<script>
const tabs = [...document.querySelectorAll("nav button")];
const logs = document.querySelector("#logs");
const status = document.querySelector("#status");
const gallery = document.querySelector("#gallery");
const groups = document.querySelector("#image-groups");
const prediction = document.querySelector("#prediction");
const masking = document.querySelector("#masking");
const maskGroups = document.querySelector("#mask-groups");
const maskPrediction = document.querySelector("#mask-prediction");
const circleTool = document.querySelector("#circle-tool");
const freehandTool = document.querySelector("#freehand-tool");
const brushSize = document.querySelector("#brush-size");
const clearMask = document.querySelector("#clear-mask");
let selection = 0;
let maskTool = "circle";
let maskRun = 0;

function writeLog(line) {
  logs.textContent += line + "\\n";
  logs.scrollTop = logs.scrollHeight;
}

async function predict(item, button) {
  const selected = ++selection;
  for (const tile of groups.querySelectorAll("button")) {
    tile.setAttribute("aria-pressed", String(tile === button));
  }
  prediction.textContent = "Running inference…";
  try {
    const response = await fetch(item.predict, {method: "POST"});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    if (selected === selection) {
      prediction.textContent = `Prediction: ${data.label} · P(Ari) ${(100 * data.p_ari).toFixed(1)}% · P(Harry) ${(100 * (1 - data.p_ari)).toFixed(1)}%`;
    }
  } catch (error) {
    if (selected === selection) prediction.textContent = error.message;
  }
}

async function showGallery() {
  const response = await fetch("/api/images");
  if (!response.ok) throw new Error("Could not load test images.");
  const {classes} = await response.json();
  groups.replaceChildren();
  let count = 0;
  for (const group of classes) {
    const panel = document.createElement("div");
    const heading = document.createElement("h3");
    heading.textContent = group.label;
    panel.append(heading);
    const row = document.createElement("div");
    row.className = "images";
    group.images.forEach((item, index) => {
      const button = document.createElement("button");
      button.className = "image";
      button.setAttribute("aria-label", `Predict ${group.label} test image ${index + 1}`);
      button.setAttribute("aria-pressed", "false");
      const img = document.createElement("img");
      img.src = item.src;
      img.alt = `${group.label} test image ${index + 1}`;
      button.append(img);
      button.addEventListener("click", () => predict(item, button));
      row.append(button);
      count++;
    });
    if (!group.images.length) row.textContent = "No test images found.";
    panel.append(row);
    groups.append(panel);
  }
  document.querySelector("#gallery-help").textContent = count === 6
    ? "Select an image to run inference."
    : "Showing the available images, up to three per class.";
  buildMaskGallery(classes);
  gallery.hidden = false;
  masking.hidden = false;
}

function setMaskTool(tool) {
  maskTool = tool;
  circleTool.setAttribute("aria-pressed", String(tool === "circle"));
  freehandTool.setAttribute("aria-pressed", String(tool === "freehand"));
}

function canvasPoint(canvas, event) {
  const bounds = canvas.getBoundingClientRect();
  return {
    x: (event.clientX - bounds.left) * canvas.width / bounds.width,
    y: (event.clientY - bounds.top) * canvas.height / bounds.height,
  };
}

function paintCircle(context, point) {
  context.fillStyle = "#000";
  context.beginPath();
  context.arc(point.x, point.y, Number(brushSize.value), 0, Math.PI * 2);
  context.fill();
}

function paintLine(context, from, to) {
  context.strokeStyle = "#000";
  context.lineWidth = Number(brushSize.value);
  context.lineCap = "round";
  context.lineJoin = "round";
  context.beginPath();
  context.moveTo(from.x, from.y);
  context.lineTo(to.x, to.y);
  context.stroke();
}

async function inferMasked(canvas, label) {
  const run = ++maskRun;
  maskPrediction.textContent = `Running inference for ${label}…`;
  canvas.closest(".mask-card").querySelector("canvas").setAttribute("aria-busy", "true");
  try {
    const response = await fetch("/api/predict-mask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({image: canvas.toDataURL("image/png")}),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    if (run === maskRun) {
      maskPrediction.textContent = `${label}: ${data.label} · P(Ari) ${(100 * data.p_ari).toFixed(1)}% · P(Harry) ${(100 * (1 - data.p_ari)).toFixed(1)}%`;
    }
  } catch (error) {
    if (run === maskRun) maskPrediction.textContent = error.message;
  } finally {
    canvas.setAttribute("aria-busy", "false");
  }
}

function makeMaskCard(item, label, index) {
  const figure = document.createElement("figure");
  figure.className = "mask-card";
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  canvas.dataset.originalSrc = item.src;
  canvas.setAttribute("aria-label", `Draw mask on ${label} test image ${index + 1}`);
  const context = canvas.getContext("2d");
  const image = new Image();
  image.onload = () => {
    const scale = Math.min(1, 512 / image.naturalWidth, 512 / image.naturalHeight);
    canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
  };
  image.src = item.src;
  let drawing = false;
  let lastPoint = null;
  canvas.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    canvas.setPointerCapture(event.pointerId);
    const point = canvasPoint(canvas, event);
    drawing = true;
    lastPoint = point;
    if (maskTool === "circle") paintCircle(context, point);
    else paintLine(context, point, point);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!drawing) return;
    event.preventDefault();
    const point = canvasPoint(canvas, event);
    if (maskTool === "freehand") paintLine(context, lastPoint, point);
    lastPoint = point;
  });
  const finishDrawing = (event) => {
    if (!drawing) return;
    drawing = false;
    lastPoint = null;
    if (event.pointerId !== undefined && canvas.hasPointerCapture(event.pointerId)) {
      canvas.releasePointerCapture(event.pointerId);
    }
    inferMasked(canvas, label);
  };
  canvas.addEventListener("pointerup", finishDrawing);
  canvas.addEventListener("pointercancel", finishDrawing);
  const caption = document.createElement("figcaption");
  caption.textContent = `${label} ${index + 1}`;
  figure.append(canvas, caption);
  return {figure, canvas, context};
}

function buildMaskGallery(classes) {
  maskGroups.replaceChildren();
  for (const group of classes) {
    const panel = document.createElement("div");
    panel.className = "mask-panel";
    const heading = document.createElement("h3");
    heading.textContent = group.label;
    const row = document.createElement("div");
    row.className = "mask-images";
    group.images.forEach((item, index) => row.append(makeMaskCard(item, group.label, index).figure));
    panel.append(heading, row);
    maskGroups.append(panel);
  }
}

circleTool.addEventListener("click", () => setMaskTool("circle"));
freehandTool.addEventListener("click", () => setMaskTool("freehand"));
clearMask.addEventListener("click", () => {
  maskRun++;
  for (const canvas of maskGroups.querySelectorAll("canvas")) {
    const context = canvas.getContext("2d");
    const image = new Image();
    image.onload = () => context.drawImage(image, 0, 0, canvas.width, canvas.height);
    image.src = canvas.dataset.originalSrc;
  }
  maskPrediction.textContent = "Draw on an image to run inference.";
});

async function runDemo(active) {
  selection++;
  maskRun++;
  for (const button of tabs) {
    button.disabled = true;
    button.setAttribute("aria-pressed", String(button === active));
  }
  gallery.hidden = true;
  masking.hidden = true;
  prediction.textContent = "";
  logs.textContent = "";
  status.textContent = "Starting in 3 seconds…";
  try {
    const response = await fetch(`/api/run/${active.dataset.demo}`, {method: "POST"});
    if (!response.ok) throw new Error((await response.json()).error);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = "";
    let finished = false;
    function handleEvent(line) {
      const event = JSON.parse(line);
      if (event.type === "log") writeLog(event.message);
      if (event.type === "status") status.textContent = event.message;
      if (event.type === "error") throw new Error(event.message);
      if (event.type === "done") finished = true;
    }
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      pending += value;
      const lines = pending.split("\\n");
      pending = lines.pop();
      for (const line of lines) if (line) handleEvent(line);
    }
    if (pending.trim()) handleEvent(pending);
    if (!finished) throw new Error("The training stream ended unexpectedly.");
    if (active.dataset.demo === "binary") await showGallery();
    status.textContent = "Training complete";
  } catch (error) {
    writeLog(error.message);
    status.textContent = "Run failed";
  } finally {
    tabs.forEach(button => button.disabled = false);
  }
}

tabs.forEach(button => button.addEventListener("click", () => runDemo(button)));
</script>
</body>
</html>
"""


def event(kind, message=""):
    return json.dumps({"type": kind, "message": message}) + "\n"


def checkpoint_version():
    if not MODEL_PATH.is_file():
        return None
    stat = MODEL_PATH.stat()
    return stat.st_mtime_ns, stat.st_size


def run_script(command, require_model):
    if not model_lock.acquire(blocking=False):
        yield event("error", "Another run or prediction is in progress.")
        return
    try:
        old_version = checkpoint_version() if require_model else None
        yield event("status", "Starting in 3 seconds…")
        time.sleep(3)
        yield event("status", "Training…")
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        try:
            with subprocess.Popen(
                command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            ) as process:
                try:
                    for line in process.stdout:
                        yield event("log", line.rstrip("\r\n"))
                    exit_code = process.wait()
                finally:
                    if process.poll() is None:
                        process.terminate()
            if exit_code:
                yield event("error", f"Training exited with code {exit_code}.")
                return
            if require_model and checkpoint_version() in (None, old_version):
                yield event("error", f"Training did not save fresh weights to {MODEL_PATH.relative_to(ROOT)}.")
                return
        except OSError as exc:
            yield event("error", str(exc))
            return
    finally:
        model_lock.release()
    yield event("done")


@app.before_request
def block_cross_site_posts():
    if request.method == "POST" and request.headers.get("Sec-Fetch-Site") == "cross-site":
        abort(403)


@app.get("/")
def index():
    return render_template_string(HTML)


@app.post("/api/run/<demo>")
def run_demo(demo):
    script = SCRIPTS.get(demo)
    if script is None:
        return jsonify(error="Unknown demo."), 404
    if not (ROOT / script).is_file():
        return jsonify(error=f"Missing script: {script}"), 404
    uv = shutil.which("uv")
    if uv is None:
        return jsonify(error="uv was not found on PATH."), 503
    if model_lock.locked():
        return jsonify(error="Another run or prediction is in progress."), 409
    return Response(
        run_script([uv, "run", script], require_model=demo == "binary"),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def sample_images(class_name):
    folder = TEST_DIR / class_name
    if not folder.is_dir():
        return []
    paths = [
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_TYPES
        and path.resolve().is_relative_to(TEST_DIR.resolve())
    ]
    return sorted(paths, key=lambda path: (" - copy" in path.stem.lower(), path.name.lower()))[:3]


def get_image(class_name, index):
    if class_name not in LABELS:
        abort(404)
    paths = sample_images(class_name)
    if index >= len(paths):
        abort(404)
    return paths[index]


@app.get("/api/images")
def list_images():
    return jsonify(classes=[
        {"label": label, "images": [
            {"src": url_for("test_image", class_name=class_name, index=index),
             "predict": url_for("infer", class_name=class_name, index=index)}
            for index, _ in enumerate(sample_images(class_name))
        ]}
        for class_name, label in LABELS.items()
    ])


@app.get("/api/images/<class_name>/<int:index>")
def test_image(class_name, index):
    return send_file(get_image(class_name, index))


def predict_ari_image(image):
    import torch
    from torch import nn
    from torchvision import transforms

    # Same layer names, sizes and preprocessing as 003-bin-classification.py.
    model = nn.Module()
    model.layers = nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 64 * 64, 64),
        nn.ReLU(),
        nn.Linear(64, 1),
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    transform = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])
    pixels = transform(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        return torch.sigmoid(model.layers(pixels)).item()


def predict_ari(path):
    from PIL import Image

    with Image.open(path) as image:
        return predict_ari_image(image)


@app.post("/api/predict/<class_name>/<int:index>")
def infer(class_name, index):
    if class_name not in LABELS or index >= len(sample_images(class_name)):
        return jsonify(error="Test image not found."), 404
    path = get_image(class_name, index)
    if not model_lock.acquire(blocking=False):
        return jsonify(error="Wait for training to finish."), 409
    try:
        if not MODEL_PATH.is_file():
            return jsonify(error="Train the binary classifier first."), 409
        p_ari = predict_ari(path)
    except (OSError, RuntimeError, ImportError, ValueError) as exc:
        return jsonify(error=f"Inference failed: {exc}"), 500
    finally:
        model_lock.release()
    return jsonify(label="Ari" if p_ari >= 0.5 else "Harry", p_ari=p_ari)


@app.post("/api/predict-mask")
def infer_mask():
    from PIL import Image

    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image", "")
    if not isinstance(image_data, str) or "," not in image_data:
        return jsonify(error="A drawn image is required."), 400
    try:
        encoded = image_data.split(",", 1)[1]
        image_bytes = base64.b64decode(encoded, validate=True)
        image = Image.open(BytesIO(image_bytes))
        image.load()
    except (ValueError, OSError, binascii.Error) as exc:
        return jsonify(error=f"Could not read the drawn image: {exc}"), 400

    if not model_lock.acquire(blocking=False):
        return jsonify(error="Wait for training to finish."), 409
    try:
        if not MODEL_PATH.is_file():
            return jsonify(error="Train the binary classifier first."), 409
        p_ari = predict_ari_image(image)
    except (OSError, RuntimeError, ImportError, ValueError) as exc:
        return jsonify(error=f"Inference failed: {exc}"), 500
    finally:
        model_lock.release()
    return jsonify(label="Ari" if p_ari >= 0.5 else "Harry", p_ari=p_ari)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, threaded=True)
