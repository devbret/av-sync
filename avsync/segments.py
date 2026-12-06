from typing import List, Dict, Tuple, Optional

import numpy as np
import librosa

from .beats import superflux_onset_env, detect_onsets_percussive, track_beats

def _merge_min_seg(segs: List[Tuple[float, float]], min_seg: float, duration: float) -> List[Tuple[float, float]]:
    merged: List[Tuple[float, float]] = []
    carry = None
    for s, e in segs:
        if carry is None:
            if (e - s) < min_seg and len(segs) > 1:
                carry = [s, e]
            else:
                merged.append((s, e))
        else:
            carry[1] = e
            if (carry[1] - carry[0]) >= min_seg:
                merged.append((carry[0], carry[1]))
                carry = None
    if carry is not None:
        if merged and (carry[1] - carry[0]) < min_seg:
            merged[-1] = (merged[-1][0], carry[1])
        else:
            merged.append((carry[0], carry[1]))
    return [(max(0.0, s), min(duration, e)) for s, e in merged if e > s + 1e-6]

def _snap_segments(
    segs: List[Tuple[float, float]],
    beat_times: np.ndarray,
    tol_s: float,
    duration: float
) -> List[Tuple[float, float]]:
    if beat_times is None or len(beat_times) == 0 or tol_s <= 0 or len(segs) < 2:
        return segs
    bts = np.asarray(beat_times, dtype=float)
    boundaries = [0.0] + [float(e) for _, e in segs]
    snapped = [0.0]
    for b in boundaries[1:-1]:
        j  = int(np.argmin(np.abs(bts - b)))
        nb = float(bts[j])
        snapped.append(nb if abs(nb - b) <= tol_s else b)
    snapped.append(boundaries[-1])

    cleaned = sorted(set(min(max(0.0, x), duration) for x in snapped))
    return [(cleaned[i], cleaned[i + 1]) for i in range(len(cleaned) - 1) if cleaned[i + 1] > cleaned[i] + 1e-6]

def choose_segments(
    y: np.ndarray,
    sr: int,
    hop: int,
    n_fft: int,
    min_seg: float,
    mode: str,
    onset_kwargs: Dict,
    y_perc: Optional[np.ndarray] = None,
    beat_times: Optional[np.ndarray] = None,
    beat_frames: Optional[np.ndarray] = None,
    env_perc: Optional[np.ndarray] = None,
    tempo: float = 0.0,
    snap: bool = True,
    snap_tol_beats: float = 0.5,
    beats_per_bar: int = 4,
    bpm: float = 0.0,
    subdiv: int = 1,
    beat_refine_s: float = 0.06
) -> Tuple[List[Tuple[float, float]], float]:
    duration = len(y) / sr

    if mode == "grid":
        if not bpm or bpm <= 0:
            raise RuntimeError("segment-mode grid requires --bpm > 0.")
        subdiv = int(max(1, subdiv))
        step = (60.0 / float(bpm)) / float(subdiv)
        if step <= 1e-6:
            return [(0.0, duration)], duration
        times = np.arange(0.0, duration + 1e-9, step, dtype=float)
        if times.size < 2:
            return [(0.0, duration)], duration
        segs = [(float(times[i]), float(min(duration, times[i+1]))) for i in range(times.size - 1)]
        return _merge_min_seg(segs, min_seg, duration), duration

    if y_perc is None:
        _, y_perc = librosa.effects.hpss(y, margin=(1.0, 2.0))
    if env_perc is None:
        env_perc = superflux_onset_env(y_perc, sr, hop, n_fft)
    if beat_frames is None or beat_times is None:
        tempo, beat_frames, beat_times = track_beats(env_perc, sr, hop)
    beat_frames = np.asarray(beat_frames)
    beat_times  = np.asarray(beat_times, dtype=float)

    onset_frames = detect_onsets_percussive(y_perc, sr, hop, n_fft, **onset_kwargs)
    onset_times  = librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop)

    if beat_frames.size and env_perc.size:
        accent_at_beats = env_perc[np.clip(beat_frames, 0, env_perc.size - 1)]
    else:
        accent_at_beats = np.array([])

    def segments_from_onsets(times: np.ndarray) -> List[Tuple[float, float]]:
        if len(times) < 2:
            return [(0.0, duration)]
        times = np.clip(times, 0, duration)
        t = np.concatenate([[0.0], times, [duration]])
        return [(float(t[i]), float(t[i + 1])) for i in range(len(t) - 1)]

    def segments_from_bars(bt: np.ndarray, accent: np.ndarray, bpb: int = 4) -> List[Tuple[float, float]]:
        n = len(bt)
        if n < bpb:
            return [(0.0, duration)]
        best_phase, best_score = 0, -1.0
        for phase in range(bpb):
            idxs = np.arange(phase, n, bpb)
            sc = float(np.mean(accent[idxs])) if accent.size and idxs.size else 0.0
            if sc > best_score:
                best_score, best_phase = sc, phase
        downbeats = [float(bt[i]) for i in range(best_phase, n, bpb)]
        bars = sorted(set([0.0] + downbeats + [duration]))
        return [(bars[i], bars[i + 1]) for i in range(len(bars) - 1)]

    if mode == "beats":
        grid = np.asarray(beat_times, dtype=float)
        grid = grid[(grid > 1e-3) & (grid < duration - 1e-3)]
        subdiv = int(max(1, subdiv))
        if subdiv > 1 and grid.size >= 2:
            fine: List[float] = []
            for a, b in zip(grid[:-1], grid[1:]):
                fine.extend(float(a + (b - a) * k / subdiv) for k in range(subdiv))
            fine.append(float(grid[-1]))
            grid = np.array(fine, dtype=float)
        if beat_refine_s > 0 and grid.size:
            peak_kwargs = dict(onset_kwargs)
            peak_kwargs["backtrack"] = False
            peak_frames = detect_onsets_percussive(y_perc, sr, hop, n_fft, **peak_kwargs)
            peaks = librosa.frames_to_time(peak_frames, sr=sr, hop_length=hop)
            if peaks.size:
                near = peaks[np.argmin(np.abs(peaks[None, :] - grid[:, None]), axis=1)]
                grid = np.where(np.abs(near - grid) <= beat_refine_s, near, grid)
        cuts = [0.0]
        for g in sorted(set(float(x) for x in grid)):
            if g > cuts[-1] + 1e-3 and g < duration - 1e-3:
                cuts.append(g)
        cuts.append(duration)
        segs = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i] + 1e-6]
        return _merge_min_seg(segs, min_seg, duration), duration

    if mode == "onsets":
        segs = segments_from_onsets(onset_times)
    elif mode == "bars":
        segs = segments_from_bars(beat_times, accent_at_beats, beats_per_bar)
    else:
        segs_on = segments_from_onsets(onset_times)
        med_on  = np.median([e - s for s, e in segs_on]) if segs_on else 0
        if len(onset_times) >= 12 and med_on >= 0.25:
            segs = segs_on
        else:
            segs = segments_from_bars(beat_times, accent_at_beats, beats_per_bar)

    if snap and beat_times.size:
        if tempo and tempo > 0:
            beat_period = 60.0 / float(tempo)
        elif beat_times.size >= 2:
            beat_period = float(np.median(np.diff(beat_times)))
        else:
            beat_period = 0.0
        segs = _snap_segments(segs, beat_times, snap_tol_beats * beat_period, duration)

    return _merge_min_seg(segs, min_seg, duration), duration
