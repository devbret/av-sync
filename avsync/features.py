import math
from typing import List, Dict, Tuple, Optional

import numpy as np
from scipy.ndimage import uniform_filter1d

FEATURE_DIMS = ("pace", "burst", "groove", "brightness", "noise", "bass", "density", "warmth", "slope")
MOTION_DIMS  = ("pace", "burst", "groove")
BASE_WEIGHTS = {"pace": 1.0, "burst": 1.0, "groove": 0.25, "brightness": 0.6, "noise": 0.4,
                "bass": 0.4, "density": 0.3, "warmth": 0.3, "slope": 0.3}
_DIM = {name: i for i, name in enumerate(FEATURE_DIMS)}

def _rolling_mean(x: np.ndarray, size: int) -> np.ndarray:
    return uniform_filter1d(np.asarray(x, dtype=float), size=max(1, int(size)), mode="nearest")

def _rolling_std(x: np.ndarray, size: int) -> np.ndarray:
    x  = np.asarray(x, dtype=float)
    m  = _rolling_mean(x, size)
    m2 = _rolling_mean(x * x, size)
    return np.sqrt(np.maximum(m2 - m * m, 0.0))

def _context_groove(x: np.ndarray, ctx: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 8:
        return np.zeros(n, dtype=float)
    ctx  = int(max(8, min(ctx, n)))
    W    = np.lib.stride_tricks.sliding_window_view(x, ctx)
    Wc   = W - W.mean(axis=1, keepdims=True)
    mags = np.abs(np.fft.rfft(Wc, axis=1))[:, 1:]
    g    = mags.max(axis=1) / (mags.sum(axis=1) + 1e-9)
    pad_l = (n - g.size) // 2
    return np.pad(g, (pad_l, n - g.size - pad_l), mode="edge")

def _cut_flags(diff: np.ndarray) -> np.ndarray:
    diff = np.asarray(diff, dtype=float)
    if diff.size < 3:
        return np.zeros_like(diff)
    d   = diff[1:]
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med))) * 1.4826
    thr = max(med + 4.0 * mad, 10.0)
    return (diff > thr).astype(float)

def _raw_video_features(v: Dict) -> Optional[Dict[str, np.ndarray]]:
    tl = v["timeline"]
    if tl["times"].size == 0:
        return None
    step   = float(v["step"])
    motion = np.asarray(tl["scores"], dtype=float)
    cuts   = _cut_flags(tl["diff"])
    return {
        "pace":       motion,
        "burst":      _rolling_std(motion, round(0.5 / step)),
        "groove":     _context_groove(motion, round(4.0 / step)),
        "brightness": np.asarray(tl["luma"], dtype=float),
        "contrast":   np.asarray(tl["contrast"], dtype=float),
        "noise":      np.asarray(tl["edges"], dtype=float),
        "density":    _rolling_mean(cuts, round(2.0 / step)) / step,
        "warmth":     np.asarray(tl["sat"], dtype=float),
        "slope":      np.asarray(tl["div"], dtype=float),
    }

def _rank01(x: np.ndarray, sorted_ref: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if sorted_ref.size == 0:
        return np.full(x.shape, 0.5, dtype=float)
    lo = np.searchsorted(sorted_ref, x, side="left")
    hi = np.searchsorted(sorted_ref, x, side="right")
    return (lo + hi) / (2.0 * sorted_ref.size)

def build_library_features(videos: List[Dict]) -> Dict:
    raws = [_raw_video_features(v) for v in videos]
    live = [r for r in raws if r is not None]
    for r in live:
        r["bass"] = np.zeros_like(r["brightness"])
    refs: Dict[str, np.ndarray] = {}
    for k in [k for k in FEATURE_DIMS if k != "bass"] + ["contrast"]:
        refs[k] = np.sort(np.concatenate([r[k] for r in live])) if live else np.array([], dtype=float)
    for r in live:
        r["bass"] = 0.5 * (1.0 - _rank01(r["brightness"], refs["brightness"])) + 0.5 * (1.0 - _rank01(r["contrast"], refs["contrast"]))
    refs["bass"] = np.sort(np.concatenate([r["bass"] for r in live])) if live else np.array([], dtype=float)

    def spread(k: str) -> bool:
        ref = refs[k]
        return ref.size > 0 and (float(ref[-1]) - float(ref[0])) > 1e-9

    active = [spread(k) for k in FEATURE_DIMS]
    bounds = {k: ((float(refs[k][0]), float(refs[k][-1])) if refs[k].size else (0.0, 0.0)) for k in refs}

    for v, r in zip(videos, raws):
        if r is None:
            v["feat"]    = None
            v["profile"] = None
            continue
        feat = np.stack([_rank01(r[k], refs[k]) for k in FEATURE_DIMS], axis=1)
        v["feat"]    = feat
        v["profile"] = feat.mean(axis=0)
    return {"videos": videos, "active": np.array(active, dtype=bool), "bounds": bounds}

def classify_audio_segment(feat: Dict, rms_q: Tuple[float, float], onset_q: Tuple[float, float]) -> str:
    energy, trans = feat["rms"], feat["onset_avg"]
    if energy >= rms_q[1] or trans >= onset_q[1]:
        return "fast"
    if energy <= rms_q[0] and trans <= onset_q[0]:
        return "slow"
    return "medium"

def _minmax01(x: np.ndarray) -> Tuple[np.ndarray, float, float]:
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo <= 1e-9:
        return np.zeros_like(x, dtype=float), lo, hi
    return (x - lo) / (hi - lo), lo, hi

def build_segment_profiles(segments: List[Dict]) -> List[Dict]:
    arr = lambda k: np.array([s["features"].get(k, 0.0) for s in segments], dtype=float)

    rms       = arr("rms")
    onset_rt  = arr("onset_rate")
    beat_cf   = arr("beat_conf")
    roll85    = arr("rolloff85_mean")
    flatn     = arr("flatness_mean")
    subr      = arr("sub_ratio")
    nov       = arr("novelty")
    onset_std = arr("onset_std")
    nov_std   = arr("novelty_std")
    slope     = arr("rms_slope")
    warm_raw  = np.array([
        s["features"].get("mode_conf", 0.5) if s["features"].get("mode", "major") == "major"
        else 1.0 - s["features"].get("mode_conf", 0.5)
        for s in segments
    ], dtype=float)

    rms01,      _, _ = _minmax01(rms)
    onset01,    _, _ = _minmax01(onset_rt)
    beat01,     _, _ = _minmax01(beat_cf)
    bright01,   _, _ = _minmax01(roll85)
    noise01,    _, _ = _minmax01(flatn)
    bass01,     _, _ = _minmax01(subr)
    nov01,      _, _ = _minmax01(nov)
    onsetstd01, _, _ = _minmax01(onset_std)
    novstd01,   _, _ = _minmax01(nov_std)
    slope01,    _, _ = _minmax01(slope)
    warm01,     _, _ = _minmax01(warm_raw)

    profiles = []
    for i in range(len(segments)):
        pace  = float(0.45*rms01[i] + 0.35*onset01[i] + 0.20*beat01[i])
        burst = float(0.5*onsetstd01[i] + 0.5*novstd01[i])
        profiles.append({
            "pace":       pace,
            "burst":      burst,
            "groove":     float(beat01[i]),
            "brightness": float(bright01[i]),
            "noise":      float(noise01[i]),
            "bass":       float(bass01[i]),
            "novelty":    float(nov01[i]),
            "density":    float(onset01[i]),
            "warmth":     float(warm01[i]),
            "slope":      float(slope01[i])
        })
    for k in FEATURE_DIMS:
        vals = np.array([p[k] for p in profiles], dtype=float)
        ranks = _rank01(vals, np.sort(vals))
        for p, x in zip(profiles, ranks):
            p[k] = float(x)
    return profiles

def profile_vector(p: Dict) -> np.ndarray:
    return np.array([float(p.get(k, 0.5)) for k in FEATURE_DIMS], dtype=float)

def feature_weights(visual_weight: float, active: np.ndarray, pairing: str) -> np.ndarray:
    vw = max(0.0, float(visual_weight))
    w  = np.array([BASE_WEIGHTS[k] * (1.0 if k in MOTION_DIMS else vw) for k in FEATURE_DIMS], dtype=float)
    w *= np.asarray(active, dtype=float)
    if pairing != "smart":
        w[:] = 0.0
    return w

def _interp_curve(times_src: np.ndarray, values_src: np.ndarray, times_q: np.ndarray) -> np.ndarray:
    if times_src.size == 0 or values_src.size == 0 or times_q.size == 0:
        return np.zeros_like(times_q, dtype=float)
    return np.interp(times_q, times_src.astype(float), values_src.astype(float),
                     left=float(values_src[0]), right=float(values_src[-1]))

def build_audio_curve_for_segments(
    curves: Dict,
    segments: List[Dict],
    vt_step: float,
    curve_method: str = "novelty"
) -> List[np.ndarray]:
    hop_times = curves["hop_times"]
    if curve_method == "onset":
        base = curves["onset_env"]
    elif curve_method == "rms":
        base = curves["rms"]
    else:
        base = curves["novelty"]

    base01, _, _ = _minmax01(base.astype(float))
    base01 = uniform_filter1d(base01, size=3)

    seg_curves: List[np.ndarray] = []
    for s in segments:
        start = float(s["start"])
        end   = float(s["end"])
        dur   = max(1e-9, end - start)

        n = max(2, int(math.ceil(dur / max(1e-6, vt_step))))
        t = start + np.arange(n, dtype=float) * float(vt_step)
        t = np.clip(t, start, max(start, end - 1e-6))

        seg_curve = _interp_curve(hop_times, base01, t)
        seg_curves.append(seg_curve.astype(float))
    return seg_curves
