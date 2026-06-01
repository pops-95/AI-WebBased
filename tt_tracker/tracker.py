import os
import subprocess
from collections import deque

import cv2
import numpy as np
import torch

from TrackNetV3.model import TrackNet

# TrackNetV3 defaults
HEIGHT = 288
WIDTH = 512

# Default checkpoint path (override with TRACKNET_CKPT env var)
DEFAULT_TRACKNET_CKPT = os.environ.get("TRACKNET_CKPT", "TrackNetV3/ckpts/TrackNet_best.pt")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required but not available. Please install CUDA-enabled PyTorch.")

device = torch.device("cuda")

def _create_tracknet(seq_len: int, bg_mode: str) -> torch.nn.Module:
    if bg_mode == "subtract":
        in_dim = seq_len
    elif bg_mode == "subtract_concat":
        in_dim = seq_len * 4
    elif bg_mode == "concat":
        in_dim = (seq_len + 1) * 3
    else:
        in_dim = seq_len * 3
    return TrackNet(in_dim=in_dim, out_dim=seq_len)


def load_tracknet(
    tracknet_ckpt_path: str = DEFAULT_TRACKNET_CKPT, *, require_cuda: bool = False
) -> tuple[torch.nn.Module, int, str]:
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for inference but is not available (torch.cuda.is_available() is False).")

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    if not os.path.exists(tracknet_ckpt_path):
        raise FileNotFoundError(
            f"TrackNetV3 checkpoint not found at '{tracknet_ckpt_path}'. "
            "Set TRACKNET_CKPT to a valid .pt file (for example: TrackNetV3/ckpts/TrackNet_best.pt)."
        )

    ckpt = torch.load(tracknet_ckpt_path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "model" in ckpt:
        param_dict = ckpt.get("param_dict", {}) or {}
        seq_len = int(param_dict.get("seq_len", 8))
        bg_mode = str(param_dict.get("bg_mode", ""))  # '', subtract, subtract_concat, concat
        model = _create_tracknet(seq_len=seq_len, bg_mode=bg_mode).to(device)
        model.load_state_dict(ckpt["model"])
    elif isinstance(ckpt, torch.nn.Module):
        # Fallback for checkpoints saved as full model objects
        model = ckpt.to(device)
        seq_len = 8
        bg_mode = ""
    else:
        raise ValueError(f"Unrecognized checkpoint format in '{tracknet_ckpt_path}'.")

    model.eval()
    return model, seq_len, bg_mode


def _predict_location(binary_heatmap_uint8: np.ndarray) -> tuple[int, int, int, int]:
    if np.amax(binary_heatmap_uint8) == 0:
        return 0, 0, 0, 0

    cnts, _ = cv2.findContours(binary_heatmap_uint8.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0, 0, 0, 0

    rects = [cv2.boundingRect(ctr) for ctr in cnts]
    x, y, w, h = max(rects, key=lambda r: r[2] * r[3])
    return x, y, w, h


def _compute_median_rgb(video_path: str, sample_limit: int = 180) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if frame_count > 0:
        sample_count = min(sample_limit, frame_count)
        sample_indices = np.linspace(0, frame_count - 1, sample_count, dtype=int)
        frames = []
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame_bgr = cap.read()
            if not ret:
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_rgb = cv2.resize(frame_rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
            frames.append(frame_rgb)
    else:
        frames = []
        stride = 5
        i = 0
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if i % stride == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frame_rgb = cv2.resize(frame_rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                frames.append(frame_rgb)
                if len(frames) >= sample_limit:
                    break
            i += 1

    cap.release()
    if not frames:
        raise ValueError("Unable to sample frames for median background.")

    median_rgb = np.median(np.stack(frames, axis=0).astype(np.float32), axis=0).astype(np.uint8)
    return median_rgb


def _build_input_tensor(seq_rgb_uint8: list[np.ndarray], bg_mode: str, median_rgb_uint8: np.ndarray | None) -> torch.Tensor:
    if len(seq_rgb_uint8) == 0:
        raise ValueError("Empty frame sequence.")

    if bg_mode in {"subtract", "subtract_concat", "concat"} and median_rgb_uint8 is None:
        raise ValueError(f"bg_mode='{bg_mode}' requires a median background image.")

    frames = []
    for img_rgb in seq_rgb_uint8:
        if bg_mode == "subtract":
            diff = np.sum(np.absolute(img_rgb.astype(np.int16) - median_rgb_uint8.astype(np.int16)), axis=2).astype(
                np.uint8
            )
            diff = diff.reshape(1, HEIGHT, WIDTH)
            frames.append(diff)
        elif bg_mode == "subtract_concat":
            diff = np.sum(np.absolute(img_rgb.astype(np.int16) - median_rgb_uint8.astype(np.int16)), axis=2).astype(
                np.uint8
            )
            diff = diff.reshape(1, HEIGHT, WIDTH)
            img_chw = np.moveaxis(img_rgb, -1, 0)
            frames.append(np.concatenate((img_chw, diff), axis=0))
        else:
            frames.append(np.moveaxis(img_rgb, -1, 0))

    x = np.concatenate(frames, axis=0)  # (L*C, H, W) or (L, H, W) for subtract
    if bg_mode == "concat":
        median_chw = np.moveaxis(median_rgb_uint8, -1, 0)
        x = np.concatenate((median_chw, x), axis=0)

    x = x.astype(np.float32) / 255.0
    return torch.from_numpy(x).unsqueeze(0)  # (1, C, H, W)


def process_video(
    video_path: str,
    tracknet_ckpt_path: str = DEFAULT_TRACKNET_CKPT,
    *,
    output_video_path: str | None = None,
    require_cuda: bool = False,
) -> dict:
    model, seq_len, bg_mode = load_tracknet(tracknet_ckpt_path, require_cuda=require_cuda)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")

    ret, first_frame = cap.read()
    if not ret:
        cap.release()
        raise ValueError("Video contains no frames.")

    orig_h, orig_w = first_frame.shape[0], first_frame.shape[1]
    x_scale = orig_w / WIDTH
    y_scale = orig_h / HEIGHT
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    writer = None
    tmp_avi_path = None
    if output_video_path is not None:
        os.makedirs(os.path.dirname(output_video_path) or ".", exist_ok=True)

        # OpenCV MP4 writers are often unreliable across platforms (missing moov atom, unplayable file).
        # Write an AVI first (MJPG) then transcode to an H.264 MP4 via ffmpeg for in-browser playback.
        tmp_avi_path = os.path.splitext(output_video_path)[0] + ".avi"
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(tmp_avi_path, fourcc, float(fps), (orig_w, orig_h))
        if not writer.isOpened():
            cap.release()
            raise ValueError("Unable to initialize VideoWriter for output video.")

    median_rgb = None
    if bg_mode in {"subtract", "subtract_concat", "concat"}:
        cap.release()
        median_rgb = _compute_median_rgb(video_path)
        cap = cv2.VideoCapture(video_path)
        _ = cap.read()  # consume first frame again

    window = deque(maxlen=seq_len)
    first_rgb = cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)
    first_rgb = cv2.resize(first_rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    window.append(first_rgb)

    ball_positions: list[tuple[int, int]] = []

    if writer is not None:
        writer.write(first_frame)

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb = cv2.resize(frame_rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        window.append(frame_rgb)

        if len(window) < seq_len:
            if writer is not None:
                writer.write(frame_bgr)
            continue

        x = _build_input_tensor(list(window), bg_mode=bg_mode, median_rgb_uint8=median_rgb).to(device)
        with torch.no_grad():
            y_pred = model(x)  # (1, seq_len, H, W)

        heatmap = y_pred[0, -1].detach().cpu().numpy()
        binary = (heatmap > 0.5).astype(np.uint8) * 255
        x0, y0, w0, h0 = _predict_location(binary)
        pos = None
        if w0 > 0 and h0 > 0:
            cx = int((x0 + w0 / 2) * x_scale)
            cy = int((y0 + h0 / 2) * y_scale)
            pos = (cx, cy)
            ball_positions.append(pos)

        if writer is not None:
            out_frame = frame_bgr.copy()
            if pos is not None:
                cv2.circle(out_frame, pos, 10, (0, 255, 0), 2)
                cv2.circle(out_frame, pos, 3, (0, 255, 0), -1)
            writer.write(out_frame)

    cap.release()
    if writer is not None:
        writer.release()
        writer = None

    if output_video_path is not None and tmp_avi_path is not None:
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    tmp_avi_path,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "23",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    output_video_path,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        finally:
            try:
                os.remove(tmp_avi_path)
            except OSError:
                pass

    # Keep the existing UI contract (splitting by left/right side)
    mid_x = orig_w / 2
    player1, player2 = [], []
    for (x, y) in ball_positions:
        if x < mid_x:
            player1.append((x, y))
        else:
            player2.append((x, y))

    return {
        "player1": player1,
        "player2": player2,
        "meta": {
            "seq_len": seq_len,
            "bg_mode": bg_mode,
            "ckpt": tracknet_ckpt_path,
            "device": str(device),
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "output_video_path": output_video_path,
    }
