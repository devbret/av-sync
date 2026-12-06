import math, random
from typing import List, Dict, Optional

import numpy as np

from .features import _interp_curve

def _ff_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")

def build_reactive_commands(
    curves: Dict,
    beat_times: np.ndarray,
    beat_strengths: np.ndarray,
    tempo: float,
    duration: float,
    fps: int,
    cut_lead_frames: int,
    pulse_strength: float,
    react_strength: float,
    path: str
) -> bool:
    pulse_strength = float(max(0.0, pulse_strength))
    react_strength = float(max(0.0, react_strength))
    if pulse_strength <= 0 and react_strength <= 0:
        return False
    n_frames = int(math.ceil(duration * fps)) + 1
    t_video  = np.arange(n_frames, dtype=float) / float(fps)
    t_audio  = t_video + max(0, int(cut_lead_frames)) / float(fps)
    sat      = np.ones(n_frames, dtype=float)
    bright   = np.zeros(n_frames, dtype=float)

    beats = np.asarray(beat_times, dtype=float)
    if pulse_strength > 0 and beats.size:
        if tempo and tempo > 0:
            period = 60.0 / float(tempo)
        elif beats.size >= 2:
            period = float(np.median(np.diff(beats)))
        else:
            period = 0.5
        tau       = max(1.0 / fps, period / 3.0)
        strengths = np.asarray(beat_strengths, dtype=float)
        if strengths.size != beats.size:
            strengths = np.ones(beats.size, dtype=float)
        idx   = np.searchsorted(beats, t_audio, side="right") - 1
        valid = idx >= 0
        dt    = t_audio[valid] - beats[idx[valid]]
        amp   = pulse_strength * (0.5 + 0.5 * strengths[idx[valid]])
        sat[valid] = 1.0 + amp * np.exp(-dt / tau)

    if react_strength > 0:
        hop_times = np.asarray(curves.get("hop_times", np.array([])), dtype=float)
        env       = np.asarray(curves.get("onset_env", np.array([])), dtype=float)
        if hop_times.size and env.size:
            hi      = float(np.percentile(env, 95)) + 1e-9
            sampled = _interp_curve(hop_times, np.clip(env / hi, 0.0, 1.0), t_audio)
            release = math.exp(-1.0 / (fps * 0.12))
            level   = 0.0
            for k in range(n_frames):
                level     = max(float(sampled[k]), level * release)
                bright[k] = react_strength * level

    with open(path, "w", encoding="utf-8") as f:
        for k in range(n_frames):
            t_cmd = max(0.0, (k - 0.5) / float(fps))
            f.write(f"{t_cmd:.6f} [enter] eq@react saturation {sat[k]:.4f}, eq@react brightness {bright[k]:.4f};\n")
    return True

def build_ffmpeg_graph(
    audio_path: str,
    segments: List[Dict],
    chosen: List[Dict],
    fps: int,
    width: int,
    height: int,
    crf: int,
    preset: str,
    out_path: str,
    zoom_depths: Optional[List[float]] = None,
    zoom_in: Optional[List[bool]] = None,
    react_cmds: Optional[str] = None,
    trail_frames: int = 6,
    trail_decay: float = 0.70,
    trail_opacity: float = 0.35,
    trail_mode: str = "screen",
    cut_lead_frames: int = 0
):
    cut_lead_frames = int(max(0, cut_lead_frames))
    seg_frames: List[int] = []
    cum_time   = 0.0
    prev_frame = 0
    for seg in segments:
        cum_time  += max(0.0, float(seg["duration"]))
        cur_frame  = int(round(cum_time * fps)) - cut_lead_frames
        cur_frame  = max(prev_frame + 1, cur_frame)
        seg_frames.append(cur_frame - prev_frame)
        prev_frame = cur_frame

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", audio_path]
    for c, seg in zip(chosen, segments):
        start       = max(0.0, float(c.get("start", 0.0)))
        read_window = max(0.001, float(seg["duration"])) + 0.5
        cmd += ["-ss", f"{start:.6f}", "-t", f"{read_window:.6f}", "-i", c["path"]]

    rng  = random.Random(1337)
    pans = ["", "left", "right", "up", "down"]

    trail_frames   = int(max(0, trail_frames))
    trail_decay    = float(max(0.0, min(1.0, trail_decay)))
    trail_opacity  = float(max(0.0, min(1.0, trail_opacity)))
    enable_trails  = (trail_frames > 1 and trail_opacity > 0.0)

    def trail_weights(frames: int, decay: float) -> str:
        w = [decay**k for k in range(frames)]
        return " ".join(f"{x:.6f}" for x in w)

    filters, labels = [], []
    for i, (seg, ch) in enumerate(zip(segments, chosen), start=1):
        N        = max(1, int(seg_frames[i-1]))
        target   = N / float(fps)
        zoom_amt = float(zoom_depths[i-1]) if zoom_depths is not None and i-1 < len(zoom_depths) else 0.015
        inward   = bool(zoom_in[i-1]) if zoom_in is not None and i-1 < len(zoom_in) else True
        pan      = rng.choice(pans)
        prog     = f"min(1,on/{N})"

        if inward:
            z_expr = f"1+{zoom_amt:.4f}*{prog}"
        else:
            z_expr = f"1+{zoom_amt:.4f}*(1-{prog})"

        pan_frac_x = 0.0
        pan_frac_y = 0.0
        if pan == "left":  pan_frac_x = -0.02
        if pan == "right": pan_frac_x =  0.02
        if pan == "up":    pan_frac_y = -0.02
        if pan == "down":  pan_frac_y =  0.02

        x_expr = f"(iw-iw/zoom)/2+({pan_frac_x})*iw*{prog}"
        y_expr = f"(ih-ih/zoom)/2+({pan_frac_y})*ih*{prog}"

        chain  = f"[{i}:v]setpts=PTS-STARTPTS,fps={fps}"
        chain += f",tpad=stop_mode=clone:stop_duration={target + 0.5:.6f}"
        chain += f",trim=end_frame={N},setpts=PTS-STARTPTS"

        chain += f",scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos"
        chain += f",crop={width}:{height},setsar=1"
        chain += f",zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d=1:s={width}x{height}:fps={fps}"
        chain += f",eq=saturation=1.04:gamma=1.02"

        midlab  = f"seg{i}"
        chain  += f"[{midlab}]"
        filters.append(chain)

        if enable_trails:
            w      = trail_weights(trail_frames, trail_decay)
            trails = (
                f"[{midlab}]format=gbrp,split=2[{midlab}a][{midlab}b];"
                f"[{midlab}b]tmix=frames={trail_frames}:weights='{w}'[{midlab}t];"
                f"[{midlab}a][{midlab}t]blend=all_mode={trail_mode}:all_opacity={trail_opacity:.3f},format=yuv420p[v{i}]"
            )
            filters.append(trails)
            labels.append(f"[v{i}]")
        else:
            labels.append(f"[{midlab}]")

    if react_cmds:
        filters.append(f"{''.join(labels)}concat=n={len(labels)}:v=1:a=0[vcat]")
        filters.append(f"[vcat]sendcmd=f='{_ff_escape(react_cmds)}',eq@react=eval=frame[vout]")
    else:
        filters.append(f"{''.join(labels)}concat=n={len(labels)}:v=1:a=0[vout]")
    cmd += [
        "-filter_complex", ";".join(filters),
        "-map", "[vout]", "-map", "0:a:0",
        "-shortest",
        "-r", str(fps),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", preset, "-crf", str(crf),
        "-c:a", "aac",
        out_path
    ]
    return cmd
