from typing import Dict, Tuple

import numpy as np
import librosa
from scipy.ndimage import uniform_filter1d

from .beats import superflux_onset_env, track_beats, _complete_beat_grid, _beat_strengths
from .segments import choose_segments
from .sections import (detect_sections, _snap_to_segment_starts, _merge_quiet_segments,
                       _section_index_for_segments)

def key_mode_from_chroma(chroma_vec: np.ndarray) -> Tuple[str, float]:
    major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=float)
    minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=float)
    c = chroma_vec / (np.sum(chroma_vec) + 1e-9)

    # Mean-center before comparing (Pearson-style). Raw dot products are biased
    # by each template's mean level, which can favor the wrong mode.
    c = c - c.mean()
    rot_M = np.array([np.roll(major_profile - major_profile.mean(), k) for k in range(12)])
    rot_m = np.array([np.roll(minor_profile - minor_profile.mean(), k) for k in range(12)])
    sM = float(np.max(rot_M @ c))
    sN = float(np.max(rot_m @ c))

    # Confidence in [0, 1]: 0.5 when the modes are equally supported.
    denom = abs(sM) + abs(sN) + 1e-9
    if sM >= sN:
        return "major", 0.5 * (1.0 + (sM - sN) / denom)
    else:
        return "minor", 0.5 * (1.0 + (sN - sM) / denom)

def analyze_audio_segments(
    audio_path: str,
    min_seg: float = 0.35,
    hop: int = 256,
    n_fft: int = 1024,
    percussive_boost: float = 1.0,
    segment_mode: str = "auto",
    onset_delta: float = 0.08,
    onset_pre_max: int = 12,
    onset_post_max: int = 12,
    onset_pre_avg: int = 50,
    onset_post_avg: int = 50,
    onset_backtrack: bool = True,
    bpm: float = 0.0,
    subdiv: int = 1,
    compute_f0: bool = False,
    start_bpm: float = 120.0,
    tempo_min: float = 70.0,
    tempo_max: float = 180.0,
    beat_tracker: str = "dynamic",
    snap: bool = True,
    snap_tol_beats: float = 0.5,
    beats_per_bar: int = 4,
    sections: int = 0,
    quiet_hold_beats: float = 0.0,
    beat_refine_s: float = 0.06
) -> Dict:
    y, sr = librosa.load(audio_path, sr=22050, mono=True)

    def lufs_short(y_arr, rate):
        try:
            import pyloudnorm as pyln
        except Exception:
            return None
        meter = pyln.Meter(rate)
        try:
            return float(meter.integrated_loudness(y_arr.astype(np.float64)))
        except Exception:
            return None

    track_lufs = lufs_short(y, sr)

    y_h, y_p = librosa.effects.hpss(y, margin=(1.0, 2.0))

    if percussive_boost is not None and percussive_boost > 0:
        y = librosa.util.normalize(y_h + float(percussive_boost) * y_p)
    else:
        y = librosa.util.normalize(y)

    onset_kwargs = dict(
        delta=onset_delta,
        pre_max=onset_pre_max,
        post_max=onset_post_max,
        pre_avg=onset_pre_avg,
        post_avg=onset_post_avg,
        backtrack=onset_backtrack
    )

    env_perc = superflux_onset_env(y_p, sr, hop, n_fft)
    tempo, beat_frames, beat_times = track_beats(
        env_perc, sr, hop, start_bpm=start_bpm,
        tempo_min=tempo_min, tempo_max=tempo_max, tracker=beat_tracker
    )
    beat_times     = _complete_beat_grid(np.asarray(beat_times, dtype=float), tempo, len(y) / sr)
    beat_frames    = librosa.time_to_frames(beat_times, sr=sr, hop_length=hop)
    beat_strengths = _beat_strengths(env_perc, beat_frames)

    segments, duration = choose_segments(
        y=y,
        sr=sr,
        hop=hop,
        n_fft=n_fft,
        min_seg=min_seg,
        mode=segment_mode,
        onset_kwargs=onset_kwargs,
        y_perc=y_p,
        beat_times=beat_times,
        beat_frames=beat_frames,
        env_perc=env_perc,
        tempo=tempo,
        snap=snap,
        snap_tol_beats=snap_tol_beats,
        beats_per_bar=beats_per_bar,
        bpm=bpm,
        subdiv=subdiv,
        beat_refine_s=beat_refine_s
    )

    S_complex = librosa.stft(y, n_fft=n_fft, hop_length=hop, center=True, window="hann")
    S_mag = np.abs(S_complex)
    Pxx   = S_mag ** 2

    mel    = librosa.feature.melspectrogram(S=Pxx, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    rms  = librosa.feature.rms(S=S_mag, frame_length=n_fft, hop_length=hop, center=True)[0]
    cen  = librosa.feature.spectral_centroid(S=S_mag, sr=sr, hop_length=hop, center=True)[0]
    zcr  = librosa.feature.zero_crossing_rate(y=y, hop_length=hop, center=True)[0]

    onset_env = librosa.onset.onset_strength(S=mel, sr=sr, hop_length=hop, center=True)

    rolloff85 = librosa.feature.spectral_rolloff(S=S_mag, sr=sr, roll_percent=0.85, hop_length=hop)[0]
    rolloff95 = librosa.feature.spectral_rolloff(S=S_mag, sr=sr, roll_percent=0.95, hop_length=hop)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=S_mag, sr=sr, hop_length=hop, center=True)[0]
    flatness  = librosa.feature.spectral_flatness(S=S_mag, hop_length=hop, center=True)[0]

    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    hfc   = np.sum((S_mag.T * freqs).T, axis=0) / (np.sum(S_mag, axis=0) + 1e-9)

    mfcc   = librosa.feature.mfcc(S=mel_db, sr=sr, n_mfcc=13)
    dmfcc  = librosa.feature.delta(mfcc)
    ddmfcc = librosa.feature.delta(mfcc, order=2)

    H   = librosa.feature.rms(y=y_h, hop_length=hop, center=True)[0]
    P   = librosa.feature.rms(y=y_p, hop_length=hop, center=True)[0]
    hpr = (H + 1e-9) / (P + 1e-9)

    chroma     = librosa.feature.chroma_stft(S=S_mag, sr=sr, hop_length=hop, n_fft=n_fft)
    chroma_dom = np.max(chroma, axis=0) / (np.sum(chroma, axis=0) + 1e-9)

    tonnetz = librosa.feature.tonnetz(chroma=chroma)

    beat_idx  = np.clip(beat_frames, 0, len(onset_env) - 1) if len(beat_frames) else beat_frames
    beat_conf = float(np.mean(onset_env[beat_idx])) if len(beat_frames) else 0.0

    onset_frames_all = librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop, units="frames")
    onset_times_all  = librosa.frames_to_time(onset_frames_all, sr=sr, hop_length=hop)

    if compute_f0:
        try:
            f0 = librosa.yin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'),
                             sr=sr, frame_length=n_fft, hop_length=hop)
            voiced_mask = np.isfinite(f0) & (f0 > 0)
        except Exception:
            f0 = None
            voiced_mask = None
    else:
        f0 = None
        voiced_mask = None

    mel_freqs = librosa.mel_frequencies(n_mels=mel.shape[0], fmin=0, fmax=sr/2)
    sub_mask  = mel_freqs < 80
    low_mask  = (mel_freqs >= 80)  & (mel_freqs < 300)
    mid_mask  = (mel_freqs >= 300) & (mel_freqs < 2500)
    high_mask = mel_freqs >= 2500

    mel_norm = mel / (np.maximum(np.sum(mel, axis=0, keepdims=True), 1e-9))
    flux     = np.maximum(0.0, np.diff(mel_norm, axis=1))
    novelty  = np.sum(flux, axis=0)
    novelty  = np.pad(novelty, (1, 0), mode="edge")

    def smooth(a):
        return uniform_filter1d(a, size=3)

    rms_s, cen_s, zcr_s, on_s = map(smooth, (rms, cen, zcr, onset_env))
    roll85_s     = smooth(rolloff85)
    roll95_s     = smooth(rolloff95)
    bw_s         = smooth(bandwidth)
    flat_s       = smooth(flatness)
    hfc_s        = smooth(hfc)
    hpr_s        = smooth(hpr)
    chroma_dom_s = smooth(chroma_dom)
    novelty_s    = smooth(novelty)

    n = min(*[len(a) for a in (rms_s, cen_s, zcr_s, on_s, roll85_s, roll95_s, bw_s, flat_s, hfc_s, hpr_s, chroma_dom_s, novelty_s)])
    rms_s, cen_s, zcr_s, on_s = (a[:n] for a in (rms_s, cen_s, zcr_s, on_s))
    roll85_s, roll95_s, bw_s, flat_s, hfc_s, hpr_s, chroma_dom_s, novelty_s = (
        a[:n] for a in (roll85_s, roll95_s, bw_s, flat_s, hfc_s, hpr_s, chroma_dom_s, novelty_s)
    )

    mfcc = mfcc[:, :n]; dmfcc = dmfcc[:, :n]; ddmfcc = ddmfcc[:, :n]
    if tonnetz.shape[1] > n:
        tonnetz = tonnetz[:, :n]

    hop_times = librosa.frames_to_time(np.arange(n), sr=sr, hop_length=hop)

    beat_times_arr = np.asarray(beat_times, dtype=float) if len(beat_frames) else np.array([])
    beat_period    = (60.0 / float(tempo)) if tempo and tempo > 0 else 0.0
    min_section_s  = max(6.0, 2.0 * beats_per_bar * beat_period)
    section_times  = detect_sections(mfcc, chroma[:, :n], hop_times, duration, sections, min_section_s,
                                     beat_times_arr, beat_period)
    section_times  = _snap_to_segment_starts(section_times, segments)
    if quiet_hold_beats and quiet_hold_beats > 0 and beat_period > 0:
        segments = _merge_quiet_segments(segments, rms_s, hop_times, float(quiet_hold_beats) * beat_period, section_times)
    section_idx = _section_index_for_segments(segments, section_times)

    chroma_mean_track           = np.mean(chroma[:, :n], axis=1)
    global_mode, global_mode_conf = key_mode_from_chroma(chroma_mean_track)

    out = []
    for k, (s, e) in enumerate(segments):
        i0   = int(np.searchsorted(hop_times, s, side='left'))
        i1   = int(np.searchsorted(hop_times, e, side='left'))
        sl   = slice(i0, i1)
        dur  = max(1e-9, float(e - s))
        n_sl = i1 - i0

        def seg_mean(a): return float(np.mean(a[sl])) if n_sl > 0 else 0.0
        def seg_std(a):  return float(np.std(a[sl]))  if n_sl > 0 else 0.0

        rms_mean    = seg_mean(rms_s)
        rms_slope   = float(np.polyfit(np.arange(n_sl, dtype=float), rms_s[sl], 1)[0] * n_sl / (rms_mean + 1e-9)) if n_sl >= 2 else 0.0
        cen_mean    = seg_mean(cen_s)
        zcr_mean    = seg_mean(zcr_s)
        on_mean     = seg_mean(on_s);     on_std     = seg_std(on_s)
        roll85_mean = seg_mean(roll85_s); roll85_std = seg_std(roll85_s)
        roll95_mean = seg_mean(roll95_s); roll95_std = seg_std(roll95_s)
        bw_mean     = seg_mean(bw_s);     bw_std     = seg_std(bw_s)
        flat_mean   = seg_mean(flat_s);   flat_std   = seg_std(flat_s)
        hfc_mean    = seg_mean(hfc_s);    hfc_std    = seg_std(hfc_s)
        hpr_mean    = seg_mean(hpr_s)
        chroma_dom_mean = seg_mean(chroma_dom_s)
        novelty_mean    = seg_mean(novelty_s); nov_std = seg_std(novelty_s)

        mfcc_seg   = mfcc[:, sl]
        dmfcc_seg  = dmfcc[:, sl]
        ddmfcc_seg = ddmfcc[:, sl]
        if n_sl > 0:
            mfcc_means   = mfcc_seg.mean(axis=1).tolist()
            mfcc_stds    = mfcc_seg.std(axis=1).tolist()
            dmfcc_means  = dmfcc_seg.mean(axis=1).tolist()
            dmfcc_stds   = dmfcc_seg.std(axis=1).tolist()
            ddmfcc_means = ddmfcc_seg.mean(axis=1).tolist()
            ddmfcc_stds  = ddmfcc_seg.std(axis=1).tolist()
        else:
            zeros13 = [0.0] * 13
            mfcc_means = list(zeros13); mfcc_stds    = list(zeros13)
            dmfcc_means= list(zeros13); dmfcc_stds   = list(zeros13)
            ddmfcc_means=list(zeros13); ddmfcc_stds  = list(zeros13)

        mel_seg  = mel[:, sl]
        mel_tot  = float(np.sum(mel_seg) + 1e-9)
        sub_ratio  = float(np.sum(mel_seg[sub_mask,  :]) / mel_tot) if mel_seg.size else 0.0
        low_ratio  = float(np.sum(mel_seg[low_mask,  :]) / mel_tot) if mel_seg.size else 0.0
        mid_ratio  = float(np.sum(mel_seg[mid_mask,  :]) / mel_tot) if mel_seg.size else 0.0
        high_ratio = float(np.sum(mel_seg[high_mask, :]) / mel_tot) if mel_seg.size else 0.0

        on_in      = onset_times_all[(onset_times_all >= s) & (onset_times_all < e)]
        onset_rate = float(len(on_in) / dur)
        ioi_std    = float(np.std(np.diff(on_in))) if len(on_in) >= 2 else 0.0

        if beat_times_arr.size:
            local_beats = (beat_times_arr >= s) & (beat_times_arr < e)
            local_conf  = float(np.mean(onset_env[beat_idx][local_beats])) if np.any(local_beats) else beat_conf
        else:
            local_conf = 0.0

        if f0 is not None:
            f0_seg     = f0[sl]
            vm         = voiced_mask[sl] if voiced_mask is not None else None
            voiced_pct = float(np.mean(vm)) if vm is not None and vm.size else 0.0
            f0_med     = float(np.median(f0_seg[np.isfinite(f0_seg)])) if f0_seg.size and np.any(np.isfinite(f0_seg)) else 0.0
        else:
            voiced_pct, f0_med = 0.0, 0.0

        chroma_seg = chroma[:, sl]
        if chroma_seg.size and np.sum(chroma_seg) > 1e-6:
            mode_lbl, mode_conf = key_mode_from_chroma(np.mean(chroma_seg, axis=1))
        else:
            mode_lbl, mode_conf = global_mode, global_mode_conf

        if tonnetz.shape[1] == len(hop_times):
            tn = tonnetz[:, sl]
            tonnetz_std = float(np.mean(np.std(tn, axis=1))) if tn.size else 0.0
        else:
            tonnetz_std = 0.0

        segment_samples = y[int(s*sr):int(e*sr)]
        peak  = float(np.max(np.abs(segment_samples))) if segment_samples.size else 0.0
        crest = float(peak / (rms_mean + 1e-9))

        out.append({
            "start": float(s),
            "end": float(e),
            "duration": float(dur),
            "section": int(section_idx[k]),
            "features": {
                "rms": rms_mean,
                "rms_slope": rms_slope,
                "centroid": cen_mean,
                "zcr": zcr_mean,
                "onset_avg": on_mean,
                "track_lufs": track_lufs,
                "crest_factor": crest,
                "tempo_bpm": float(tempo),
                "beat_conf": float(local_conf),
                "onset_rate": onset_rate,
                "ioi_std": ioi_std,
                "hfc_mean": hfc_mean,
                "hfc_std": hfc_std,
                "rolloff85_mean": roll85_mean,
                "rolloff85_std": roll85_std,
                "rolloff95_mean": roll95_mean,
                "rolloff95_std": roll95_std,
                "bandwidth_mean": bw_mean,
                "bandwidth_std": bw_std,
                "flatness_mean": flat_mean,
                "flatness_std": flat_std,
                "hpr": hpr_mean,
                "mfcc_means": mfcc_means,
                "mfcc_stds": mfcc_stds,
                "dmfcc_means": dmfcc_means,
                "dmfcc_stds": dmfcc_stds,
                "ddmfcc_means": ddmfcc_means,
                "ddmfcc_stds": ddmfcc_stds,
                "chroma_dominance": chroma_dom_mean,
                "mode": mode_lbl,
                "mode_conf": float(mode_conf),
                "tonnetz_std": tonnetz_std,
                "novelty": novelty_mean,
                "sub_ratio": sub_ratio,
                "low_ratio": low_ratio,
                "mid_ratio": mid_ratio,
                "high_ratio": high_ratio,
                "voiced_pct": voiced_pct,
                "f0_median_hz": f0_med,
                "onset_std": on_std,
                "novelty_std": nov_std
            }
        })

    curves = {
        "hop_times": hop_times.astype(float),
        "onset_env": on_s.astype(float),
        "novelty":   novelty_s.astype(float),
        "rms":       rms_s.astype(float),
    }

    sections_out = [
        {"index": i, "start": float(t),
         "end": float(section_times[i + 1] if i + 1 < len(section_times) else duration)}
        for i, t in enumerate(section_times)
    ]

    return {"sr": sr, "duration": duration, "tempo": float(tempo), "beat_times": beat_times_arr,
            "beat_strengths": np.asarray(beat_strengths, dtype=float), "segments": out, "curves": curves,
            "sections": sections_out}
