async function upload() {
    const fileInput = document.getElementById("videoInput");
    const file = fileInput.files[0];
    const progressEl = document.getElementById("uploadProgress");
    const statusEl = document.getElementById("statusText");
    const uploadBtn = document.getElementById("uploadBtn");
    const streamEl = document.getElementById("stream");

    if (!file) {
        statusEl.textContent = "Please choose a video file first.";
        return;
    }

    let formData = new FormData();
    formData.append("video", file);

    // Reset UI
    uploadBtn.disabled = true;
    progressEl.max = 100;
    progressEl.value = 0;
    progressEl.removeAttribute("data-mode");
    statusEl.textContent = "Uploading...";
    streamEl.removeAttribute("src");

    const data = await new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open("POST", "/upload", true);

        xhr.upload.onprogress = (e) => {
            if (!e.lengthComputable) return;
            const pct = Math.round((e.loaded / e.total) * 100);
            progressEl.value = pct;
            statusEl.textContent = `Uploading... ${pct}%`;
        };

        xhr.onload = () => {
            const isJson = (xhr.getResponseHeader("content-type") || "").includes("application/json");
            const payload = isJson ? JSON.parse(xhr.responseText || "{}") : { error: "Unexpected response" };
            if (xhr.status >= 200 && xhr.status < 300) resolve(payload);
            else reject(payload);
        };

        xhr.onerror = () => reject({ error: "Network error while uploading." });

        // Switch status to processing once upload completes
        xhr.upload.onload = () => {
            progressEl.value = 100;
            statusEl.textContent = "Upload complete. Starting live detection...";
        };

        xhr.send(formData);
    });

    if (data.job_id) {
        streamEl.src = `/stream/${data.job_id}?t=${Date.now()}`;
        statusEl.textContent = "Live detection running...";
        pollLive(data.job_id);
        pollResult(data.job_id);
    } else if (data.error) {
        statusEl.textContent = `Error: ${data.error}`;
    } else {
        statusEl.textContent = "Uploaded, but no job id was returned.";
    }
    uploadBtn.disabled = false;
}

function drawTableMap(result) {
    const ctx = document.getElementById("tableMap").getContext("2d");
    const metaEl = document.getElementById("meta");

    // Fit backing store to CSS size for sharp drawing
    const rect = ctx.canvas.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    if (ctx.canvas.width !== w || ctx.canvas.height !== h) {
        ctx.canvas.width = w;
        ctx.canvas.height = h;
    }
    ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);

    if (result.error) return;
    if (result.meta) {
        const m = result.meta;
        metaEl.textContent = `device: ${m.device || ""}\nseq_len: ${m.seq_len ?? ""}\nbg_mode: ${m.bg_mode ?? ""}\nckpt: ${m.ckpt ?? ""}`;
    } else {
        metaEl.textContent = "";
    }

    const videoW = result.meta && result.meta.video_w ? result.meta.video_w : null;
    const videoH = result.meta && result.meta.video_h ? result.meta.video_h : null;

    drawBoard(ctx);

    (result.player1 || []).forEach((p) => drawPoint(ctx, p, "red", videoW, videoH));
    (result.player2 || []).forEach((p) => drawPoint(ctx, p, "blue", videoW, videoH));

    (result.drop_points1 || []).forEach((p) => drawDropPoint(ctx, p, "orange", videoW, videoH));
    (result.drop_points2 || []).forEach((p) => drawDropPoint(ctx, p, "cyan", videoW, videoH));
}

function drawPoint(ctx, p, color, videoW, videoH) {
    const { x, y } = projectToBoard(ctx, p, videoW, videoH);
    let gradient = ctx.createRadialGradient(
        x, y, 0,
        x, y, 10
    );

    gradient.addColorStop(0, color);
    gradient.addColorStop(1, "transparent");

    ctx.fillStyle = gradient;
    ctx.fillRect(x - 10, y - 10, 20, 20);
}

function drawDropPoint(ctx, p, color, videoW, videoH) {
    const { x, y } = projectToBoard(ctx, p, videoW, videoH);
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "white";
    ctx.stroke();
}

function drawBoard(ctx) {
    const w = ctx.canvas.width;
    const h = ctx.canvas.height;
    const pad = Math.floor(Math.min(w, h) * 0.08);
    const x0 = pad;
    const y0 = pad;
    const bw = w - pad * 2;
    const bh = h - pad * 2;

    // Table background
    ctx.fillStyle = "rgba(0, 0, 0, 0.18)";
    ctx.fillRect(0, 0, w, h);

    ctx.fillStyle = "rgba(22, 163, 74, 0.22)";
    ctx.fillRect(x0, y0, bw, bh);

    // Outer border
    ctx.lineWidth = 2;
    ctx.strokeStyle = "rgba(255,255,255,0.7)";
    ctx.strokeRect(x0, y0, bw, bh);

    // Center line
    ctx.beginPath();
    ctx.moveTo(x0 + bw / 2, y0);
    ctx.lineTo(x0 + bw / 2, y0 + bh);
    ctx.strokeStyle = "rgba(255,255,255,0.35)";
    ctx.stroke();

    // Net
    ctx.beginPath();
    ctx.moveTo(x0, y0 + bh / 2);
    ctx.lineTo(x0 + bw, y0 + bh / 2);
    ctx.setLineDash([6, 6]);
    ctx.strokeStyle = "rgba(255,255,255,0.25)";
    ctx.stroke();
    ctx.setLineDash([]);
}

function projectToBoard(ctx, p, videoW, videoH) {
    // Projection: normalize by the original video resolution.
    // For accurate "on-table" coordinates, a homography/calibration step is needed.
    const w = ctx.canvas.width;
    const h = ctx.canvas.height;
    const pad = Math.floor(Math.min(w, h) * 0.08);
    const bw = w - pad * 2;
    const bh = h - pad * 2;

    if (!videoW || !videoH) {
        // fallback
        const nx0 = Math.max(0, Math.min(1, p[0] / (w * 5)));
        const ny0 = Math.max(0, Math.min(1, p[1] / (h * 5)));
        return { x: pad + nx0 * bw, y: pad + ny0 * bh };
    }

    const nx = Math.max(0, Math.min(1, p[0] / videoW));
    const ny = Math.max(0, Math.min(1, p[1] / videoH));
    return { x: pad + nx * bw, y: pad + ny * bh };
}

async function pollResult(jobId) {
    const statusEl = document.getElementById("statusText");
    try {
        const res = await fetch(`/result/${jobId}`, { cache: "no-store" });
        const data = await res.json();
        if (data.error) {
            statusEl.textContent = `Error: ${data.error}`;
            return;
        }
        if (data.status === "done" && data.result) {
            statusEl.textContent = "Done.";
            drawTableMap(data.result);
            return;
        }
        if (data.status === "error") {
            statusEl.textContent = `Error: ${data.error || "Processing failed."}`;
            return;
        }
        setTimeout(() => pollResult(jobId), 900);
    } catch (e) {
        setTimeout(() => pollResult(jobId), 1400);
    }
}

async function pollLive(jobId) {
    try {
        const res = await fetch(`/live/${jobId}`, { cache: "no-store" });
        const data = await res.json();
        if (data && data.live) {
            drawTableMap(data.live);
        }
    } catch (e) {
        // ignore
    } finally {
        setTimeout(() => pollLive(jobId), 300);
    }
}

// Show backend errors nicely
window.addEventListener("unhandledrejection", (e) => {
    const statusEl = document.getElementById("statusText");
    const uploadBtn = document.getElementById("uploadBtn");
    uploadBtn.disabled = false;
    const err = e.reason && e.reason.error ? e.reason.error : "Upload failed.";
    statusEl.textContent = `Error: ${err}`;
});

// Input preview + filename label
(() => {
    const fileInput = document.getElementById("videoInput");
    const fileNameEl = document.getElementById("fileName");
    const inputVideo = document.getElementById("inputVideo");
    let prevUrl = null;

    fileInput.addEventListener("change", () => {
        const file = fileInput.files && fileInput.files[0];
        if (!file) return;
        fileNameEl.textContent = file.name;
        if (prevUrl) URL.revokeObjectURL(prevUrl);
        prevUrl = URL.createObjectURL(file);
        inputVideo.src = prevUrl;
        inputVideo.load();
    });
})();
