"""Flask server exposing the generator over HTTP.
Used for the Synology NAS build (default port 1134) and local demos.
Same API + same UI as the hosted web preview:
  GET  /                -> web UI (mobile-friendly, Indonesian)
  GET  /health          -> status JSON
  GET  /api/stats       -> model/size stats JSON
  POST /api/generate    -> JSON {prompt, seconds, effort, seed, img1, img2}
                           (images as dataURLs) -> JSON {id, tags_str, ...}
  GET  /api/video/<id>.mp4 -> generated MP4 (supports Range)
  POST /generate        -> legacy multipart endpoint, returns raw MP4
Usage: python -m aivgen.server --port 1134
"""
import argparse
import base64
import json
import os
import tempfile
import threading
import time
import uuid

from flask import Flask, request, send_file, jsonify, Response

from .infer import Pipeline, EFFORT_PROFILES
from .tags import tag_string

app = Flask(__name__)
PIPELINE = None
LOCK = threading.Lock()
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
WEBUI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webui.html")
KEEP_FILES = 30
PARAMS_M = 23.33


def _cleanup():
    try:
        files = [os.path.join(OUT_DIR, f) for f in os.listdir(OUT_DIR) if f.endswith(".mp4")]
        files.sort(key=os.path.getmtime, reverse=True)
        for f in files[KEEP_FILES:]:
            try:
                os.remove(f)
            except OSError:
                pass
    except OSError:
        pass


def _decode_image(data_url, path):
    import re
    m = re.match(r"^data:image/(png|jpeg|jpg|webp|gif);base64,(.+)$", data_url or "", re.S)
    if not m:
        return None
    with open(path, "wb") as f:
        f.write(base64.b64decode(m.group(2)))
    return path


def _dir_size_mb(d):
    total = 0
    for f in os.listdir(d):
        p = os.path.join(d, f)
        if os.path.isfile(p):
            total += os.path.getsize(p)
    return round(total / (1024 * 1024), 1)


@app.get("/")
def home():
    with open(WEBUI, "rb") as f:
        return Response(f.read(), mimetype="text/html")


@app.get("/health")
def health():
    return jsonify(status="ok", model_params_million=PARAMS_M, port=PORT,
                   effort_levels=list(EFFORT_PROFILES))


@app.get("/api/stats")
def stats():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return jsonify(params_m=PARAMS_M,
                   checkpoints_mb=_dir_size_mb(os.path.join(root, "checkpoints")),
                   audio_mb=_dir_size_mb(os.path.join(root, "audio_dataset")),
                   ram_mb=507, scenes=12, fps=12, res="320x320")


@app.post("/api/generate")
def api_generate():
    body = request.get_json(silent=True) or {}
    prompt = (body.get("prompt") or "").strip() or None
    try:
        seconds = float(body.get("seconds", 5))
    except (TypeError, ValueError):
        seconds = 5.0
    effort = body.get("effort") if body.get("effort") in EFFORT_PROFILES else "normal"
    seed = body.get("seed")
    try:
        seed = int(seed) if seed is not None else None
    except (TypeError, ValueError):
        seed = None
    tmp = tempfile.mkdtemp(prefix="aivgen_req_")
    p1 = _decode_image(body.get("img1"), os.path.join(tmp, "img1.png"))
    p2 = _decode_image(body.get("img2"), os.path.join(tmp, "img2.png"))
    os.makedirs(OUT_DIR, exist_ok=True)
    gid = uuid.uuid4().hex[:12]
    out = os.path.join(OUT_DIR, f"{gid}.mp4")
    try:
        with LOCK:
            r = PIPELINE.generate(prompt, seconds, p1, p2, out, seed=seed, effort=effort)
    except Exception as e:  # noqa: BLE001 - report pipeline errors to the client
        return jsonify(ok=False, error=str(e)), 500
    finally:
        try:
            for f in os.listdir(tmp):
                os.remove(os.path.join(tmp, f))
            os.rmdir(tmp)
        except OSError:
            pass
    _cleanup()
    return jsonify(ok=True, id=gid, prompt=prompt, tags_str=tag_string(r["tags"]),
                   seconds=r["seconds"], frames=r["frames"],
                   audio_class=r["audio_class"], effort=r["effort"],
                   seed_used=r["seed_used"], gen_seconds=r["gen_seconds"])


@app.get("/api/video/<gid>.mp4")
def api_video(gid):
    import re
    if not re.fullmatch(r"[a-f0-9]{12}", gid):
        return jsonify(ok=False, error="bad id"), 400
    path = os.path.join(OUT_DIR, f"{gid}.mp4")
    if not os.path.isfile(path):
        return jsonify(ok=False, error="not found"), 404
    return send_file(path, mimetype="video/mp4", conditional=True)


@app.post("/generate")
def generate_legacy():
    """Legacy multipart endpoint (returns raw MP4 directly)."""
    prompt = request.form.get("prompt", "").strip()
    try:
        seconds = float(request.form.get("seconds", 5))
    except ValueError:
        seconds = 5.0
    effort = request.form.get("effort") if request.form.get("effort") in EFFORT_PROFILES else "normal"
    img1 = request.files.get("img1")
    img2 = request.files.get("img2")
    tmp = tempfile.mkdtemp(prefix="aivgen_srv_")
    p1 = p2 = None
    if img1 and img1.filename:
        p1 = os.path.join(tmp, "img1.png"); img1.save(p1)
    if img2 and img2.filename:
        p2 = os.path.join(tmp, "img2.png"); img2.save(p2)
    out = os.path.join(tmp, f"gen_{int(time.time())}.mp4")
    with LOCK:
        PIPELINE.generate(prompt or None, seconds, p1, p2, out, effort=effort)
    return send_file(out, mimetype="video/mp4",
                     as_attachment=False, download_name="generated.mp4")


if __name__ == "__main__":
    PIPELINE = Pipeline()
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=1134)
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()
    PORT = args.port
    os.makedirs(OUT_DIR, exist_ok=True)
    app.run(host=args.host, port=args.port, threaded=True)
