from typing import List, Tuple, Optional

import numpy as np
import librosa

QUIET_QUANTILE = 0.35

def detect_sections(
    mfcc: np.ndarray,
    chroma: np.ndarray,
    hop_times: np.ndarray,
    duration: float,
    k: int,
    min_section_s: float,
    beat_times: Optional[np.ndarray] = None,
    beat_period: float = 0.0
) -> List[float]:
    n = min(mfcc.shape[1], chroma.shape[1], hop_times.size)
    if n < 8 or duration < 2.0 * min_section_s:
        return [0.0]
    frame_dt = float(hop_times[1] - hop_times[0]) if n > 1 else 0.0116
    stride   = max(1, int(round(0.25 / frame_dt)))
    blocks   = np.arange(0, n, stride)
    X  = np.vstack([mfcc[:, :n], chroma[:, :n]])
    Xs = librosa.util.sync(X, blocks, aggregate=np.mean)
    Xs = (Xs - Xs.mean(axis=1, keepdims=True)) / (Xs.std(axis=1, keepdims=True) + 1e-9)
    if k <= 0:
        k = int(np.clip(round(duration / 20.0), 2, 16))
    k = int(min(k, max(1, Xs.shape[1] // 4)))
    if k < 2:
        return [0.0]
    bounds = librosa.segment.agglomerative(Xs, k)
    times  = [float(hop_times[min(n - 1, int(blocks[min(int(b), blocks.size - 1)]))]) for b in bounds]
    if beat_times is not None and len(beat_times) and beat_period > 0:
        bts = np.asarray(beat_times, dtype=float)
        snapped = []
        for t in times:
            j  = int(np.argmin(np.abs(bts - t)))
            nb = float(bts[j])
            snapped.append(nb if abs(nb - t) <= 0.5 * beat_period else t)
        times = snapped
    kept = [0.0]
    for t in sorted(set(times)):
        if t - kept[-1] >= min_section_s and (duration - t) >= 0.5 * min_section_s:
            kept.append(float(t))
    return kept

def _snap_to_segment_starts(times: List[float], segs: List[Tuple[float, float]]) -> List[float]:
    if not segs:
        return [0.0]
    starts = np.array([s for s, _ in segs], dtype=float)
    out = [0.0]
    for t in times[1:]:
        j  = int(np.argmin(np.abs(starts - t)))
        st = float(starts[j])
        if st > out[-1] + 1e-6:
            out.append(st)
    return out

def _merge_quiet_segments(
    segs: List[Tuple[float, float]],
    rms_s: np.ndarray,
    hop_times: np.ndarray,
    hold_len: float,
    section_times: List[float]
) -> List[Tuple[float, float]]:
    if len(segs) < 3 or hold_len <= 0:
        return segs
    energy = []
    for s, e in segs:
        i0 = int(np.searchsorted(hop_times, s, side="left"))
        i1 = int(np.searchsorted(hop_times, e, side="left"))
        energy.append(float(np.mean(rms_s[i0:i1])) if i1 > i0 else 0.0)
    energy = np.array(energy, dtype=float)
    thr    = float(np.quantile(energy, QUIET_QUANTILE))
    starts = set(round(t, 6) for t in section_times)
    out: List[Tuple[float, float]] = []
    i = 0
    while i < len(segs):
        s, e = segs[i]
        if energy[i] <= thr:
            j = i + 1
            while (j < len(segs) and energy[j] <= thr
                   and (segs[j][1] - s) <= hold_len + 1e-6
                   and round(segs[j][0], 6) not in starts):
                e = segs[j][1]
                j += 1
            out.append((s, e))
            i = j
        else:
            out.append((s, e))
            i += 1
    return out

def _section_index_for_segments(segs: List[Tuple[float, float]], section_times: List[float]) -> List[int]:
    st = np.array(section_times, dtype=float)
    return [int(max(0, np.searchsorted(st, s + 1e-6, side="right") - 1)) for s, _ in segs]
