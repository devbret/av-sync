import json
import random
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np

from .config import Config
from .audio import analyze_audio_segments
from .features import classify_audio_segment, build_segment_profiles, build_audio_curve_for_segments
from .matching import choose_clips_for_segments
from .render import render_video

AUDIO_EXTS = (".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".wma")

def find_audio_files(input_dir: str) -> List[str]:
    p = Path(input_dir)
    if not p.is_dir():
        return []
    return sorted(str(f) for f in p.glob("*") if f.suffix.lower() in AUDIO_EXTS)

def process_one(
    audio_path: str,
    out_path: Path,
    cfg: Config,
    library: Dict,
    manifest_path: Optional[Path] = None,
    label: str = ""
) -> None:
    random.seed(1337)
    np.random.seed(1337)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"{label}Analyzing audio: {audio_path}")
    audio_info = analyze_audio_segments(
        audio_path,
        min_seg=cfg.min_seg,
        hop=cfg.hop,
        n_fft=cfg.n_fft,
        percussive_boost=cfg.percussive_boost,
        segment_mode=cfg.segment_mode,
        onset_delta=cfg.onset_delta,
        onset_pre_max=cfg.onset_pre_max,
        onset_post_max=cfg.onset_post_max,
        onset_pre_avg=cfg.onset_pre_avg,
        onset_post_avg=cfg.onset_post_avg,
        onset_backtrack=cfg.onset_backtrack,
        bpm=cfg.bpm,
        subdiv=cfg.subdiv,
        compute_f0=cfg.f0,
        start_bpm=cfg.start_bpm,
        tempo_min=cfg.tempo_min,
        tempo_max=cfg.tempo_max,
        beat_tracker=cfg.beat_tracker,
        snap=cfg.snap,
        snap_tol_beats=cfg.snap_tol_beats,
        beats_per_bar=cfg.beats_per_bar,
        sections=cfg.sections,
        quiet_hold_beats=cfg.quiet_hold,
        beat_refine_s=max(0.0, cfg.beat_refine_ms) / 1000.0
    )

    segments = audio_info["segments"]
    if not segments:
        raise RuntimeError(f"No segments found in {audio_path}.")
    sections = audio_info.get("sections", [])
    print(f"{label}{len(segments)} segments in {len(sections)} section(s), tempo {audio_info['tempo']:.1f} BPM")

    rms_vals   = np.array([s["features"]["rms"]       for s in segments], dtype=float)
    onset_vals = np.array([s["features"]["onset_avg"] for s in segments], dtype=float)

    def safe_quantiles(x, qs=(0.33, 0.66)):
        if len(x) < 3:
            m = float(np.median(x)) if len(x) else 0.0
            return (m, m)
        q = np.quantile(x, qs)
        return float(q[0]), float(q[1])

    rms_q   = safe_quantiles(rms_vals)
    onset_q = safe_quantiles(onset_vals)

    for s in segments:
        s["bucket"] = classify_audio_segment(s["features"], rms_q, onset_q)

    print(f"{label}Building audio segment curves ({cfg.curve_method})...")
    audio_seg_curves = None
    if cfg.clip_strategy == "timeline":
        audio_seg_curves = build_audio_curve_for_segments(
            curves=audio_info["curves"],
            segments=segments,
            vt_step=cfg.vt_step,
            curve_method=cfg.curve_method
        )

    print(f"{label}Matching clip windows (beam width {cfg.beam_width})...")
    chosen = choose_clips_for_segments(
        segments=segments,
        library=library,
        audio_seg_curves=audio_seg_curves,
        clip_strategy=cfg.clip_strategy,
        no_reuse=cfg.no_reuse,
        jitter=cfg.clip_jitter,
        diversity_cooldown=cfg.diversity_cooldown,
        pairing=cfg.pairing,
        curve_weight=cfg.curve_weight,
        align_weight=cfg.align_weight,
        min_source_gap=cfg.min_source_gap,
        clip_topk=cfg.clip_topk,
        reuse_penalty=cfg.reuse_penalty,
        beam_width=cfg.beam_width,
        visual_weight=cfg.visual_weight,
        pool_frac=cfg.pool_frac,
        impact_weight=cfg.impact_weight
    )
    distinct = len({c["path"] for c in chosen})
    avg_cost = float(np.mean([c["match_cost"] for c in chosen])) if chosen else 0.0
    print(f"{label}Used {distinct} distinct source(s) across {len(chosen)} cuts, mean match cost {avg_cost:.3f}.")

    beat_times     = np.asarray(audio_info.get("beat_times", np.array([])), dtype=float)
    beat_strengths = np.asarray(audio_info.get("beat_strengths", np.array([])), dtype=float)
    if cfg.segment_mode == "grid" and cfg.bpm and cfg.bpm > 0:
        beat_times     = np.arange(0.0, float(audio_info["duration"]), 60.0 / float(cfg.bpm), dtype=float)
        beat_strengths = np.ones(beat_times.size, dtype=float)
    profiles    = build_segment_profiles(segments)
    zoom_depths = [0.01 + 0.01 * float(p.get("pace", 0.5)) for p in profiles]
    zoom_in     = [float(s["features"].get("rms_slope", 0.0)) >= 0.0 for s in segments]

    if manifest_path is None:
        manifest_path = out_path.with_suffix(".json")
    meta = {
        "audio_path":     audio_path,
        "videos_dir":     cfg.videos_dir,
        "output_path":    str(out_path),
        "sr":             audio_info["sr"],
        "audio_duration": audio_info["duration"],
        "tempo_bpm":      audio_info.get("tempo", 0.0),
        "num_segments":   len(segments),
        "segment_mode":   cfg.segment_mode,
        "bpm":            cfg.bpm,
        "subdiv":         cfg.subdiv,
        "beat_tracker":   cfg.beat_tracker,
        "snap":           cfg.snap,
        "snap_tol_beats": cfg.snap_tol_beats,
        "beats_per_bar":  cfg.beats_per_bar,
        "align_weight":   cfg.align_weight,
        "cut_lead":       cfg.cut_lead,
        "min_source_gap": cfg.min_source_gap,
        "clip_topk":      cfg.clip_topk,
        "reuse_penalty":  cfg.reuse_penalty,
        "beam_width":     cfg.beam_width,
        "visual_weight":  cfg.visual_weight,
        "pool_frac":      cfg.pool_frac,
        "quiet_hold":     cfg.quiet_hold,
        "fps":            cfg.fps,
        "pulse_strength": cfg.pulse_strength,
        "react_strength": cfg.react_strength,
        "impact_weight":  cfg.impact_weight,
        "beat_refine_ms": cfg.beat_refine_ms,
        "beat_times":     [round(float(b), 4) for b in beat_times],
        "clip_strategy":  cfg.clip_strategy,
        "motion_method":  cfg.motion_method,
        "curve_method":   cfg.curve_method,
        "curve_weight":   cfg.curve_weight,
        "sections":       sections,
        "placements": [
            {
                "segment_start":    s["start"],
                "segment_end":      s["end"],
                "segment_duration": s["duration"],
                "section":          s.get("section", 0),
                "audio_features":   s["features"],
                "desired_bucket":   s["bucket"],
                "chosen_clip":      c["path"],
                "chosen_motion_score": c["motion_score"],
                "chosen_bucket":    c["bucket"],
                "clip_start_offset": c["start"],
                "match_cost":       c["match_cost"],
                "segment_profile":  c["segment_profile"],
                "window_profile":   c["window_profile"]
            }
            for s, c in zip(segments, chosen)
        ],
        "seed": 1337
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"{label}Wrote manifest: {manifest_path}")

    print(f"{label}Rendering with ffmpeg...")
    render_video(
        audio_path=audio_path,
        segments=segments,
        chosen=chosen,
        fps=cfg.fps,
        width=cfg.width,
        height=cfg.height,
        crf=cfg.crf,
        preset=cfg.preset,
        out_path=str(out_path),
        zoom_depths=zoom_depths,
        zoom_in=zoom_in,
        pulse_strength=cfg.pulse_strength,
        react_strength=cfg.react_strength,
        beat_times=beat_times,
        beat_strengths=beat_strengths,
        curves=audio_info["curves"],
        tempo=float(audio_info.get("tempo", 0.0)),
        duration=float(audio_info["duration"]),
        cut_lead_frames=cfg.cut_lead,
        trail_frames=cfg.trail_frames,
        trail_decay=cfg.trail_decay,
        trail_opacity=cfg.trail_opacity,
        trail_mode=cfg.trail_mode,
        chunk_size=cfg.render_chunk_size,
    )
    print(f"{label}Done -> {out_path}")
