from typing import List, Tuple

import numpy as np
import librosa
from scipy.ndimage import uniform_filter1d

def superflux_onset_env(
    y: np.ndarray,
    sr: int,
    hop: int,
    n_fft: int,
    n_mels: int = 128,
    smooth_frames: int = 3
) -> np.ndarray:
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels, power=1.0)
    S = np.log1p(S)
    D = np.diff(S, axis=1)
    D = np.maximum(D, 0.0)

    mel_freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=0, fmax=sr/2)

    def band_mask(lo, hi):
        return (mel_freqs >= lo) & (mel_freqs < hi)

    low  = D[band_mask(20,   200),  :]
    mid  = D[band_mask(200,  1500), :]
    high = D[band_mask(1500, 8000), :]

    env = (0.9*np.mean(low,  axis=0, keepdims=True) if low.size  else 0) \
        + (1.2*np.mean(mid,  axis=0, keepdims=True) if mid.size  else 0) \
        + (1.1*np.mean(high, axis=0, keepdims=True) if high.size else 0)
    env = env.ravel()

    if smooth_frames > 1:
        env = uniform_filter1d(env, size=smooth_frames)

    return np.pad(env, (1, 0), mode="edge")

def detect_onsets_percussive(
    y_perc: np.ndarray,
    sr: int,
    hop: int,
    n_fft: int,
    delta: float,
    pre_max: int,
    post_max: int,
    pre_avg: int,
    post_avg: int,
    backtrack: bool
) -> np.ndarray:
    env = superflux_onset_env(y_perc, sr, hop, n_fft)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=env,
        sr=sr,
        hop_length=hop,
        units="frames",
        pre_max=pre_max,
        post_max=post_max,
        pre_avg=pre_avg,
        post_avg=post_avg,
        delta=delta,
        backtrack=backtrack
    )
    return onset_frames

def track_beats(
    onset_env: np.ndarray,
    sr: int,
    hop: int,
    start_bpm: float = 120.0,
    tempo_min: float = 70.0,
    tempo_max: float = 180.0,
    tracker: str = "dynamic"
) -> Tuple[float, np.ndarray, np.ndarray]:
    def fold_octave(bpm: float) -> float:
        if bpm <= 0:
            return start_bpm
        while bpm < tempo_min - 1e-6:
            bpm *= 2.0
        while bpm > tempo_max + 1e-6:
            bpm /= 2.0
        return bpm

    if tracker == "plp":
        try:
            pulse = librosa.beat.plp(onset_envelope=onset_env, sr=sr, hop_length=hop)
            beat_frames = np.flatnonzero(librosa.util.localmax(pulse) & (pulse > np.median(pulse)))
            if beat_frames.size >= 2:
                beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)
                tempo = 60.0 / float(np.median(np.diff(beat_times)))
                return fold_octave(tempo), beat_frames, beat_times
        except Exception:
            pass

    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, hop_length=hop, start_bpm=start_bpm, units="frames", trim=False
    )
    tempo = float(np.atleast_1d(tempo)[0])
    corrected = fold_octave(tempo)
    if abs(corrected - tempo) > 1.0:
        try:
            tempo2, beat_frames2 = librosa.beat.beat_track(
                onset_envelope=onset_env, sr=sr, hop_length=hop,
                start_bpm=corrected, bpm=corrected, units="frames", trim=False
            )
            if np.size(beat_frames2) >= 2:
                beat_frames = beat_frames2
                tempo = float(np.atleast_1d(tempo2)[0])
            else:
                tempo = corrected
        except Exception:
            tempo = corrected
    else:
        tempo = corrected

    beat_times = librosa.frames_to_time(np.asarray(beat_frames), sr=sr, hop_length=hop)
    return float(tempo), np.asarray(beat_frames), beat_times

def _complete_beat_grid(beat_times: np.ndarray, tempo: float, duration: float) -> np.ndarray:
    bt = np.unique(np.asarray(beat_times, dtype=float))
    bt = bt[(bt >= 0.0) & (bt <= duration)]
    if tempo and tempo > 0:
        period = 60.0 / float(tempo)
    elif bt.size >= 2:
        period = float(np.median(np.diff(bt)))
    else:
        return bt
    if period <= 1e-3:
        return bt
    if bt.size == 0:
        return np.arange(0.0, duration, period, dtype=float)
    filled = [float(bt[0])]
    for a, b in zip(bt[:-1], bt[1:]):
        gap = float(b - a)
        n_missing = int(round(gap / period)) - 1
        if n_missing >= 1 and gap > 1.5 * period:
            local = gap / (n_missing + 1)
            filled.extend(float(a + local * k) for k in range(1, n_missing + 1))
        filled.append(float(b))
    lead_in: List[float] = []
    t = filled[0] - period
    while t >= 0.0:
        lead_in.append(t)
        t -= period
    tail: List[float] = []
    t = filled[-1] + period
    while t < duration - 1e-3:
        tail.append(t)
        t += period
    return np.array(sorted(lead_in) + filled + tail, dtype=float)

def _beat_strengths(env: np.ndarray, beat_frames: np.ndarray) -> np.ndarray:
    frames = np.asarray(beat_frames, dtype=int)
    if frames.size == 0 or env.size == 0:
        return np.zeros(frames.size, dtype=float)
    v  = env[np.clip(frames, 0, env.size - 1)]
    hi = float(np.percentile(v, 95)) + 1e-9
    return np.clip(v / hi, 0.0, 1.0)
