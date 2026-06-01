from flask import Flask, Response, jsonify, render_template, request
import os
import uuid
import threading

from tracker import iter_processed_frames

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

_jobs_lock = threading.Lock()
_jobs: dict[str, dict] = {}


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/result/<job_id>")
def result(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "Unknown job id"}), 404
        payload = {"job_id": job_id, "status": job.get("status", "unknown")}
        if job.get("result") is not None:
            payload["result"] = job["result"]
        if job.get("error") is not None:
            payload["error"] = job["error"]
        return jsonify(payload)

@app.route("/live/<job_id>")
def live(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return jsonify({"error": "Unknown job id"}), 404
        payload = {"job_id": job_id, "status": job.get("status", "unknown")}
        if job.get("live") is not None:
            payload["live"] = job["live"]
        if job.get("error") is not None:
            payload["error"] = job["error"]
        return jsonify(payload)


@app.route("/stream/<job_id>")
def stream(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return "Unknown job id", 404
        video_path = job["video_path"]
        if job.get("status") in {"running", "done"} and job.get("stream_active") is True:
            return "Stream already active for this job", 409
        job["status"] = "running"
        job["stream_active"] = True

    require_cuda = os.environ.get("REQUIRE_CUDA", "0") == "1"
    stream_max_width = int(os.environ.get("STREAM_MAX_WIDTH", "960"))
    stream_jpeg_quality = int(os.environ.get("STREAM_JPEG_QUALITY", "70"))
    frame_stride = int(os.environ.get("STREAM_STRIDE", "2"))

    def gen():
        try:
            it = iter_processed_frames(
                video_path,
                require_cuda=require_cuda,
                stream_max_width=stream_max_width,
                stream_jpeg_quality=stream_jpeg_quality,
                frame_stride=frame_stride,
            )
            while True:
                try:
                    jpg_bytes, event = next(it)
                except StopIteration as e:
                    result_payload = e.value
                    with _jobs_lock:
                        _jobs[job_id]["result"] = result_payload
                        if _jobs[job_id].get("live") is not None:
                            _jobs[job_id]["live"]["meta"] = result_payload.get("meta", {}) or {}
                        _jobs[job_id]["status"] = "done"
                    break

                if event and event.get("type") == "frame":
                    with _jobs_lock:
                        live_state = _jobs[job_id].setdefault(
                            "live",
                            {
                                "player1": [],
                                "player2": [],
                                "drop_points1": [],
                                "drop_points2": [],
                                "meta": {},
                            },
                        )
                        pos = event.get("pos")
                        side = event.get("side")
                        if pos is not None and side in {"player1", "player2"}:
                            live_state[side].append(pos)

                        dp = event.get("drop")
                        dp_side = event.get("drop_side")
                        if dp is not None and dp_side in {"player1", "player2"}:
                            key = "drop_points1" if dp_side == "player1" else "drop_points2"
                            live_state[key].append(dp)

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Cache-Control: no-cache\r\n"
                    b"\r\n"
                    + jpg_bytes
                    + b"\r\n"
                )
        except Exception as e:  # noqa: BLE001
            with _jobs_lock:
                _jobs[job_id]["error"] = str(e)
                _jobs[job_id]["status"] = "error"
        finally:
            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]["stream_active"] = False

    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/upload", methods=["POST"])
def upload_video():
    file = request.files["video"]
    ext = os.path.splitext(file.filename or "")[1]
    if not ext:
        ext = ".mp4"
    safe_name = f"{uuid.uuid4().hex}{ext}"
    path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
    file.save(path)

    job_id = uuid.uuid4().hex
    with _jobs_lock:
        _jobs[job_id] = {
            "video_path": path,
            "status": "queued",
            "result": None,
            "live": {"player1": [], "player2": [], "drop_points1": [], "drop_points2": [], "meta": {}},
            "error": None,
            "stream_active": False,
        }

    return jsonify({"job_id": job_id})

if __name__ == "__main__":
    app.run(debug=True)
