import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
from scipy.ndimage import uniform_filter1d
import cv2
from tqdm import tqdm

from .ffmpeg import ffprobe_duration

def _prep(frame: np.ndarray, target_w: int = 320) -> np.ndarray:
    h, w = frame.shape[:2]
    if w > target_w:
        scale = target_w / float(w)
        frame = cv2.resize(frame, (target_w, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return frame

_RADIAL_CACHE: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

def _radial_basis(shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    basis = _RADIAL_CACHE.get(shape)
    if basis is None:
        h, w = shape
        ys, xs = np.mgrid[0:h, 0:w]
        rx = xs.astype(np.float32) - (w - 1) / 2.0
        ry = ys.astype(np.float32) - (h - 1) / 2.0
        r  = np.sqrt(rx * rx + ry * ry) + 1e-6
        basis = (rx / r, ry / r)
        _RADIAL_CACHE[shape] = basis
    return basis

def _flow_stats(prev_gray: np.ndarray, gray: np.ndarray) -> Tuple[float, float]:
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, gray, None,
        pyr_scale=0.5, levels=2, winsize=15,
        iterations=2, poly_n=5, poly_sigma=1.1, flags=0
    )
    mag, _ang = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=False)
    ux, uy = _radial_basis(gray.shape)
    div = float(np.mean(ux * flow[..., 0] + uy * flow[..., 1]))
    return float(np.mean(mag)), div

def _diff_score(prev_gray: np.ndarray, gray: np.ndarray) -> float:
    return float(np.mean(cv2.absdiff(gray, prev_gray)))

def _appearance(small_bgr: np.ndarray, gray: np.ndarray) -> Tuple[float, float, float, float]:
    luma     = float(np.mean(gray)) / 255.0
    contrast = float(np.std(gray)) / 255.0
    sat      = float(np.mean(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)[..., 1])) / 255.0
    edges    = cv2.Canny(gray, 100, 200)
    return luma, contrast, sat, float(np.count_nonzero(edges)) / float(edges.size)

TIMELINE_KEYS = ("scores", "diff", "luma", "contrast", "sat", "edges", "div")

def _empty_timeline() -> Dict:
    tl = {k: np.array([], dtype=float) for k in TIMELINE_KEYS}
    tl["times"] = np.array([], dtype=float)
    tl["dur"]   = 0.0
    return tl

def motion_timeline(
    path: str,
    step_s: float = 0.25,
    max_samples: int = 1200,
    method: str = "diff",
    target_w: int = 320
) -> Dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return _empty_timeline()

    fps    = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    dur    = ffprobe_duration(path)
    if dur <= 0 and fps > 0 and frames > 0:
        dur = frames / fps
    if dur <= 0:
        cap.release()
        return _empty_timeline()
    if fps <= 0:
        fps = (frames / dur) if dur > 0 else 30.0

    step    = max(0.03, float(step_s))
    n_steps = max(1, min(int(math.ceil(dur / step)), int(max_samples)))
    times   = np.linspace(0, dur, num=n_steps, endpoint=False).astype(float)
    cols    = {k: np.zeros(n_steps, dtype=float) for k in TIMELINE_KEYS}
    target_frames = np.round(times * fps).astype(int)

    prev_gray = None
    sample_i  = 0
    idx       = -1
    while sample_i < target_frames.size:
        if not cap.grab():
            break
        idx += 1
        if idx < target_frames[sample_i]:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        small = _prep(frame, target_w)
        gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        luma, contrast, sat, edges = _appearance(small, gray)
        motion = diff = div = 0.0
        if prev_gray is not None:
            diff = _diff_score(prev_gray, gray)
            if method == "flow":
                motion, div = _flow_stats(prev_gray, gray)
            else:
                motion = diff
        while sample_i < target_frames.size and target_frames[sample_i] <= idx:
            cols["scores"][sample_i]   = motion
            cols["diff"][sample_i]     = diff
            cols["luma"][sample_i]     = luma
            cols["contrast"][sample_i] = contrast
            cols["sat"][sample_i]      = sat
            cols["edges"][sample_i]    = edges
            cols["div"][sample_i]      = div
            sample_i += 1
        prev_gray = gray

    cap.release()
    if n_steps > 3:
        cols["scores"] = uniform_filter1d(cols["scores"], size=3)
    tl = dict(cols)
    tl["times"] = times
    tl["dur"]   = float(dur)
    return tl

def _timeline_worker(args: Tuple) -> Tuple[str, Dict]:
    path, step_s, max_samples, method = args
    return path, motion_timeline(path, step_s=step_s, max_samples=max_samples, method=method)

def score_all_videos(
    videos_dir: str,
    motion_method: str = "diff",
    vt_step: float = 0.25,
    vt_max_samples: int = 1200,
    workers: Optional[int] = None
) -> List[Dict]:
    exts  = (".mp4", ".mov", ".mkv", ".webm")
    paths = sorted(str(p) for p in Path(videos_dir).glob("*") if p.suffix and p.suffix.lower() in exts)
    if not paths:
        raise RuntimeError("No video files found in videos_dir.")

    videos: List[Dict] = []
    tasks = [(p, vt_step, vt_max_samples, motion_method) for p in paths]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for path, tl in tqdm(ex.map(_timeline_worker, tasks), total=len(tasks),
                             desc=f"Analyzing video timelines ({motion_method})"):
            n    = int(tl["times"].size)
            step = float(tl["times"][1] - tl["times"][0]) if n > 1 else float(vt_step)
            ms   = float(np.mean(tl["scores"])) if n else 0.0
            videos.append({"path": path, "dur": float(tl["dur"]), "step": step,
                           "timeline": tl, "motion_score": ms})
    return videos
