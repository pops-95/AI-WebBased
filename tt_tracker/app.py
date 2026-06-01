from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import uuid
from tracker import process_video

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/outputs/<path:filename>")
def outputs(filename):
    return send_from_directory(app.config["OUTPUT_FOLDER"], filename)

@app.route("/upload", methods=["POST"])
def upload_video():
    file = request.files["video"]
    path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(path)

    try:
        out_name = f"{uuid.uuid4().hex}.mp4"
        out_path = os.path.join(app.config["OUTPUT_FOLDER"], out_name)
        require_cuda = os.environ.get("REQUIRE_CUDA", "0") == "1"
        result = process_video(path, output_video_path=out_path, require_cuda=require_cuda)
        result["output_video_url"] = f"/outputs/{out_name}"
        return jsonify(result)
    except (FileNotFoundError, ValueError) as e:
        return jsonify({"error": str(e)}), 400
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
