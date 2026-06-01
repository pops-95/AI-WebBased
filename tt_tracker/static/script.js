async function upload() {
    const fileInput = document.getElementById("videoInput");
    const file = fileInput.files[0];
    const progressEl = document.getElementById("uploadProgress");
    const statusEl = document.getElementById("statusText");
    const uploadBtn = document.getElementById("uploadBtn");
    const outputVideo = document.getElementById("outputVideo");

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
    outputVideo.removeAttribute("src");
    outputVideo.load();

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
            statusEl.textContent = "Processing (running TrackNetV3)...";
        };

        xhr.send(formData);
    });

    drawHeatmap(data);
    if (data.output_video_url) {
        outputVideo.src = `${data.output_video_url}?t=${Date.now()}`;
        outputVideo.load();
    }
    statusEl.textContent = "Done! Output video is ready.";
    uploadBtn.disabled = false;
}

function drawHeatmap(data) {
    const ctx = document.getElementById("heatmap").getContext("2d");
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

    if (data.error) return;
    if (data.meta) {
        const m = data.meta;
        metaEl.textContent = `device: ${m.device || ""}\nseq_len: ${m.seq_len ?? ""}\nbg_mode: ${m.bg_mode ?? ""}\nckpt: ${m.ckpt ?? ""}`;
    } else {
        metaEl.textContent = "";
    }

    data.player1.forEach(p => {
        drawPoint(ctx, p, "red");
    });

    data.player2.forEach(p => {
        drawPoint(ctx, p, "blue");
    });
}

function drawPoint(ctx, p, color) {
    // Keep legacy scaling from earlier UI (downscale points)
    const x = (p[0] / 5);
    const y = (p[1] / 5);
    let gradient = ctx.createRadialGradient(
        x, y, 0,
        x, y, 10
    );

    gradient.addColorStop(0, color);
    gradient.addColorStop(1, "transparent");

    ctx.fillStyle = gradient;
    ctx.fillRect(x - 10, y - 10, 20, 20);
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
