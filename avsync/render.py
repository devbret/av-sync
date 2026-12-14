"""ffmpeg rendering for beat-synced output.

Rendering is chunked: segments are processed in groups of ``chunk_size`` clips
per ffmpeg pass, each pass writing a video-only intermediate file. The chunk
files are then joined with the concat demuxer (stream copy, no decoding) and
multiplexed with the source audio. This keeps peak memory bounded no matter
how many cuts a track produces, and each chunk's filter graph is handed to
ffmpeg via ``-filter_complex_script`` so huge graphs never hit the OS
argument-size limit.
"""

import math
import os
import random
import shutil
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np

from .features import _interp_curve
from .ffmpeg import run

SEED = 1337
PAN_DIRS = ("", "left", "right", "up", "down")
PAN_FRACS = {"left": (-0.02, 0.0), "right": (0.02, 0.0),
             "up": (0.0, -0.02), "down": (0.0, 0.02)}

def _ff_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")

def compute_react_envelopes(
    curves: Optional[Dict],
    beat_times: Optional[np.ndarray],
    beat_strengths: Optional[np.ndarray],
    tempo: float,
    duration: float,
    fps: int,
    cut_lead_frames: int,
    pulse_strength: float,
    react_strength: float
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Per-frame saturation-pulse and brightness-lift envelopes.

    Both envelopes are computed once over the whole output timeline as a pure
    function of global frame index, so slicing them per render chunk keeps the
    beat pulse continuous across chunk boundaries. Returns (sat, bright), or
    (None, None) when both effects are disabled.
    """
    pulse_strength = float(max(0.0, pulse_strength))
    react_strength = float(max(0.0, react_strength))
    if pulse_strength <= 0 and react_strength <= 0:
        return None, None

    n_frames = int(math.ceil(duration * fps)) + 1
    t_video  = np.arange(n_frames, dtype=float) / float(fps)
    t_audio  = t_video + max(0, int(cut_lead_frames)) / float(fps)
    sat      = np.ones(n_frames, dtype=float)
    bright   = np.zeros(n_frames, dtype=float)

    beats = np.asarray(beat_times, dtype=float) if beat_times is not None else np.array([])
    if pulse_strength > 0 and beats.size:
        if tempo and tempo > 0:
            period = 60.0 / float(tempo)
        elif beats.size >= 2:
            period = float(np.median(np.diff(beats)))
        else:
            period = 0.5
        tau       = max(1.0 / fps, period / 3.0)
        strengths = np.asarray(beat_strengths, dtype=float) if beat_strengths is not None else np.array([])
        if strengths.size != beats.size:
            strengths = np.ones(beats.size, dtype=float)
        idx   = np.searchsorted(beats, t_audio, side="right") - 1
        valid = idx >= 0
        dt    = t_audio[valid] - beats[idx[valid]]
        amp   = pulse_strength * (0.5 + 0.5 * strengths[idx[valid]])
        sat[valid] = 1.0 + amp * np.exp(-dt / tau)

    if react_strength > 0:
        curves    = curves or {}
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

    return sat, bright

def write_react_commands(
    sat: Optional[np.ndarray],
    bright: Optional[np.ndarray],
    fps: int,
    path: str,
    frame_offset: int = 0,
    count: Optional[int] = None
) -> None:
    """Write a sendcmd file for ``count`` output frames starting at global
    frame ``frame_offset``. Times are chunk-local; envelope values are looked
    up by global frame index, so per-chunk files line up exactly with the
    single-file timeline."""
    if sat is None or bright is None:
        return
    if count is None:
        count = sat.size - frame_offset
    count = max(0, int(count))
    with open(path, "w", encoding="utf-8") as f:
        for j in range(count):
            k     = frame_offset + j
            t_cmd = max(0.0, (j - 0.5) / float(fps))
            s     = float(sat[k]) if k < sat.size else 1.0
            b     = float(bright[k]) if k < bright.size else 0.0
            f.write(f"{t_cmd:.6f} [enter] eq@react saturation {s:.4f}, eq@react brightness {b:.4f};\n")

def build_reactive_commands(
    curves: Optional[Dict],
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
    """Backwards-compatible helper: writes the full-timeline sendcmd file."""
    sat, bright = compute_react_envelopes(
        curves, beat_times, beat_strengths, tempo, duration,
        fps, cut_lead_frames, pulse_strength, react_strength
    )
    if sat is None:
        return False
    write_react_commands(sat, bright, fps, path)
    return True

def compute_seg_frames(segments: List[Dict], fps: int, cut_lead_frames: int = 0) -> List[int]:
    """Frame count per segment, computed over the whole track so cut timing
    is identical regardless of how segments are chunked for rendering."""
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
    return seg_frames

def build_segment_chain(
    input_label: str,
    out_label: str,
    frames: int,
    fps: int,
    width: int,
    height: int,
    zoom_amt: float = 0.015,
    inward: bool = True,
    pan_dir: str = "",
    enable_trails: bool = False,
    trail_frames: int = 0,
    trail_decay: float = 0.70,
    trail_opacity: float = 0.35,
    trail_mode: str = "screen"
) -> List[str]:
    """Filter chains for one segment: trim/scale/zoompan/eq, plus optional
    motion-trail blend. Returns ";"-separated chain strings whose final chain
    emits ``out_label``."""
    frames = max(1, int(frames))
    target = frames / float(fps)
    prog   = f"min(1,on/{frames})"
    z_amt  = float(zoom_amt)

    if inward:
        z_expr = f"1+{z_amt:.4f}*{prog}"
    else:
        z_expr = f"1+{z_amt:.4f}*(1-{prog})"

    pan_frac_x, pan_frac_y = PAN_FRACS.get(pan_dir, (0.0, 0.0))
    x_expr = f"(iw-iw/zoom)/2+({pan_frac_x})*iw*{prog}"
    y_expr = f"(ih-ih/zoom)/2+({pan_frac_y})*ih*{prog}"

    head = (
        f"{input_label}setpts=PTS-STARTPTS,fps={int(fps)}"
        f",tpad=stop_mode=clone:stop_duration={target + 0.5:.6f}"
        f",trim=end_frame={frames},setpts=PTS-STARTPTS"
        f",scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos"
        f",crop={width}:{height},setsar=1"
        f",zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d=1:s={width}x{height}:fps={int(fps)}"
        f",eq=saturation=1.04:gamma=1.02"
    )

    if not enable_trails:
        return [f"{head}{out_label}"]

    weights = " ".join(f"{trail_decay ** k:.6f}" for k in range(int(trail_frames)))
    mid     = out_label[1:-1] + "_src"
    return [
        f"{head}[{mid}]",
        f"[{mid}]format=gbrp,split=2[{mid}a][{mid}b]",
        f"[{mid}b]tmix=frames={int(trail_frames)}:weights='{weights}'[{mid}t]",
        f"[{mid}a][{mid}t]blend=all_mode={trail_mode}:all_opacity={float(trail_opacity):.3f},format=yuv420p{out_label}"
    ]

def build_chunk_filtergraph(
    segments_chunk: List[Dict],
    seg_frames_chunk: List[int],
    fps: int,
    width: int,
    height: int,
    zoom_depths: Optional[List[float]] = None,
    zoom_in: Optional[List[bool]] = None,
    pans: Optional[List[str]] = None,
    trail_frames: int = 6,
    trail_decay: float = 0.70,
    trail_opacity: float = 0.35,
    trail_mode: str = "screen",
    react_cmds_path: Optional[str] = None
) -> str:
    """Filter graph for one render chunk. Input pads are chunk-local
    ([0:v], [1:v], ...); the graph ends at [vout]."""
    trail_frames  = int(max(0, trail_frames))
    trail_decay   = float(max(0.0, min(1.0, trail_decay)))
    trail_opacity = float(max(0.0, min(1.0, trail_opacity)))
    enable_trails = (trail_frames > 1 and trail_opacity > 0.0)

    filters: List[str] = []
    labels:  List[str] = []
    for li in range(len(segments_chunk)):
        N      = max(1, int(seg_frames_chunk[li]))
        zoom   = float(zoom_depths[li]) if zoom_depths is not None else 0.015
        inward = bool(zoom_in[li]) if zoom_in is not None else True
        pan    = pans[li] if pans is not None else ""
        filters.extend(build_segment_chain(
            input_label=f"[{li}:v]",
            out_label=f"[v{li}]",
            frames=N,
            fps=fps,
            width=width,
            height=height,
            zoom_amt=zoom,
            inward=inward,
            pan_dir=pan,
            enable_trails=enable_trails,
            trail_frames=trail_frames,
            trail_decay=trail_decay,
            trail_opacity=trail_opacity,
            trail_mode=trail_mode
        ))
        labels.append(f"[v{li}]")

    concat = f"{''.join(labels)}concat=n={len(labels)}:v=1:a=0"
    if react_cmds_path:
        filters.append(f"{concat}[vcat]")
        filters.append(f"[vcat]sendcmd=f='{_ff_escape(react_cmds_path)}',eq@react=eval=frame[vout]")
    else:
        filters.append(f"{concat}[vout]")
    return ";".join(filters)

def _run_chunk(
    out_path: str,
    segments_chunk: List[Dict],
    chosen_chunk: List[Dict],
    filtergraph: str,
    fps: int,
    crf: int,
    preset: str,
    script_path: str
) -> None:
    """Render one chunk to a video-only intermediate file."""
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(filtergraph)

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for seg, ch in zip(segments_chunk, chosen_chunk):
        start       = max(0.0, float(ch.get("start", 0.0)))
        read_window = max(0.001, float(seg["duration"])) + 0.5
        cmd += ["-ss", f"{start:.6f}", "-t", f"{read_window:.6f}", "-i", ch["path"]]

    cmd += [
        "-filter_complex_script", script_path,
        "-map", "[vout]", "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", preset, "-crf", str(crf),
        "-r", str(fps),
        out_path
    ]
    run(cmd)

def _concat_and_mux(chunk_files: List[str], audio_path: str, out_path: str, list_path: str) -> None:
    """Join chunk files with the concat demuxer (stream copy) and mux the
    source audio. No video decoding happens here, so memory stays flat."""
    with open(list_path, "w", encoding="utf-8") as f:
        for p in chunk_files:
            f.write("file '" + p.replace("'", "'\\''") + "'\n")

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", list_path,
        "-i", audio_path,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-shortest",
        out_path
    ]
    run(cmd)

def render_video(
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
    pulse_strength: float = 0.15,
    react_strength: float = 0.08,
    beat_times: Optional[np.ndarray] = None,
    beat_strengths: Optional[np.ndarray] = None,
    curves: Optional[Dict] = None,
    tempo: float = 0.0,
    duration: float = 0.0,
    cut_lead_frames: int = 0,
    trail_frames: int = 6,
    trail_decay: float = 0.70,
    trail_opacity: float = 0.35,
    trail_mode: str = "screen",
    chunk_size: int = 32
) -> None:
    """Render the final video.

    Segments are rendered in chunks of ``chunk_size`` (0 or >= len(segments)
    renders everything in one pass). Each chunk is an independent ffmpeg
    process holding at most ``chunk_size`` source clips open, which bounds
    peak RAM. Chunk outputs are joined with the concat demuxer and muxed with
    the source audio in a final stream-copy pass.
    """
    if len(segments) == 0:
        raise RuntimeError("No segments to render.")
    if len(chosen) != len(segments):
        raise RuntimeError(f"Segment/chosen mismatch: {len(segments)} segments vs {len(chosen)} choices.")

    seg_frames = compute_seg_frames(segments, fps, cut_lead_frames)
    sat, bright = compute_react_envelopes(
        curves, beat_times, beat_strengths, tempo, duration,
        fps, cut_lead_frames, pulse_strength, react_strength
    )
    react_enabled = sat is not None

    rng  = random.Random(SEED)
    pans = [rng.choice(PAN_DIRS) for _ in segments]

    n = len(segments)
    chunk_size = int(chunk_size)
    if chunk_size <= 0 or chunk_size >= n:
        chunk_size = n

    tmpdir = tempfile.mkdtemp(prefix="avsync_render_")
    try:
        chunk_files: List[str] = []
        frame_cursor = 0
        for start in range(0, n, chunk_size):
            stop  = min(start + chunk_size, n)
            count = sum(seg_frames[start:stop])

            react_path = None
            if react_enabled:
                react_path = os.path.join(tmpdir, f"react_{start:06d}.txt")
                write_react_commands(sat, bright, fps, react_path,
                                     frame_offset=frame_cursor, count=count)

            filtergraph = build_chunk_filtergraph(
                segments_chunk=segments[start:stop],
                seg_frames_chunk=seg_frames[start:stop],
                fps=fps, width=width, height=height,
                zoom_depths=zoom_depths[start:stop] if zoom_depths is not None else None,
                zoom_in=zoom_in[start:stop] if zoom_in is not None else None,
                pans=pans[start:stop],
                trail_frames=trail_frames, trail_decay=trail_decay,
                trail_opacity=trail_opacity, trail_mode=trail_mode,
                react_cmds_path=react_path
            )

            chunk_path = os.path.join(tmpdir, f"chunk_{start:06d}.mp4")
            script_path = os.path.join(tmpdir, f"graph_{start:06d}.txt")
            _run_chunk(chunk_path, segments[start:stop], chosen[start:stop],
                       filtergraph, fps, crf, preset, script_path)
            chunk_files.append(chunk_path)
            frame_cursor += count

        _concat_and_mux(chunk_files, audio_path, out_path,
                        os.path.join(tmpdir, "chunks.txt"))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
