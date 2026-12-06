import json, os, random, tempfile
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np

from .ffmpeg import run
from .audio import analyze_audio_segments
from .features import classify_audio_segment, build_segment_profiles, build_audio_curve_for_segments
from .matching import choose_clips_for_segments
from .render import build_reactive_commands, build_ffmpeg_graph

AUDIO_EXTS = (".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".wma")

def find_audio_files(input_dir: str) -> List[str]:
    p = Path(input_dir)
    if not p.is_dir():
        return []
    return sorted(str(f) for f in p.glob("*") if f.suffix.lower() in AUDIO_EXTS)

def process_one(
    audio_path: str,
    out_path: Path,
    args,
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
        min_seg=args.min_seg,
        hop=args.hop,
        n_fft=args.n_fft,
        percussive_boost=args.percussive_boost,
        segment_mode=args.segment_mode,
        onset_delta=args.onset_delta,
        onset_pre_max=args.onset_pre_max,
        onset_post_max=args.onset_post_max,
        onset_pre_avg=args.onset_pre_avg,
        onset_post_avg=args.onset_post_avg,
        onset_backtrack=args.onset_backtrack,
        bpm=args.bpm,
        subdiv=args.subdiv,
        compute_f0=args.f0,
        start_bpm=args.start_bpm,
        tempo_min=args.tempo_min,
        tempo_max=args.tempo_max,
        beat_tracker=args.beat_tracker,
        snap=args.snap,
        snap_tol_beats=args.snap_tol_beats,
        beats_per_bar=args.beats_per_bar,
        sections=args.sections,
        quiet_hold_beats=args.quiet_hold,
        beat_refine_s=max(0.0, args.beat_refine_ms) / 1000.0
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

    print(f"{label}Building audio segment curves ({args.curve_method})...")
    audio_seg_curves = None
    if args.clip_strategy == "timeline":
        audio_seg_curves = build_audio_curve_for_segments(
            curves=audio_info["curves"],
            segments=segments,
            vt_step=args.vt_step,
            curve_method=args.curve_method
        )

    print(f"{label}Matching clip windows (beam width {args.beam_width})...")
    chosen = choose_clips_for_segments(
        segments=segments,
        library=library,
        audio_seg_curves=audio_seg_curves,
        clip_strategy=args.clip_strategy,
        no_reuse=args.no_reuse,
        jitter=args.clip_jitter,
        diversity_cooldown=args.diversity_cooldown,
        pairing=args.pairing,
        curve_weight=args.curve_weight,
        align_weight=args.align_weight,
        min_source_gap=args.min_source_gap,
        clip_topk=args.clip_topk,
        reuse_penalty=args.reuse_penalty,
        beam_width=args.beam_width,
        visual_weight=args.visual_weight,
        pool_frac=args.pool_frac,
        impact_weight=args.impact_weight
    )
    distinct = len({c["path"] for c in chosen})
    avg_cost = float(np.mean([c["match_cost"] for c in chosen])) if chosen else 0.0
    print(f"{label}Used {distinct} distinct source(s) across {len(chosen)} cuts, mean match cost {avg_cost:.3f}.")

    beat_times     = np.asarray(audio_info.get("beat_times", np.array([])), dtype=float)
    beat_strengths = np.asarray(audio_info.get("beat_strengths", np.array([])), dtype=float)
    if args.segment_mode == "grid" and args.bpm and args.bpm > 0:
        beat_times     = np.arange(0.0, float(audio_info["duration"]), 60.0 / float(args.bpm), dtype=float)
        beat_strengths = np.ones(beat_times.size, dtype=float)
    profiles    = build_segment_profiles(segments)
    zoom_depths = [0.01 + 0.01 * float(p.get("pace", 0.5)) for p in profiles]
    zoom_in     = [float(s["features"].get("rms_slope", 0.0)) >= 0.0 for s in segments]

    if manifest_path is None:
        manifest_path = out_path.with_suffix(".json")
    meta = {
        "audio_path":     audio_path,
        "videos_dir":     args.videos_dir,
        "output_path":    str(out_path),
        "sr":             audio_info["sr"],
        "audio_duration": audio_info["duration"],
        "tempo_bpm":      audio_info.get("tempo", 0.0),
        "num_segments":   len(segments),
        "segment_mode":   args.segment_mode,
        "bpm":            args.bpm,
        "subdiv":         args.subdiv,
        "beat_tracker":   args.beat_tracker,
        "snap":           args.snap,
        "snap_tol_beats": args.snap_tol_beats,
        "beats_per_bar":  args.beats_per_bar,
        "align_weight":   args.align_weight,
        "cut_lead":       args.cut_lead,
        "min_source_gap": args.min_source_gap,
        "clip_topk":      args.clip_topk,
        "reuse_penalty":  args.reuse_penalty,
        "beam_width":     args.beam_width,
        "visual_weight":  args.visual_weight,
        "pool_frac":      args.pool_frac,
        "quiet_hold":     args.quiet_hold,
        "fps":            args.fps,
        "pulse_strength": args.pulse_strength,
        "react_strength": args.react_strength,
        "impact_weight":  args.impact_weight,
        "beat_refine_ms": args.beat_refine_ms,
        "beat_times":     [round(float(b), 4) for b in beat_times],
        "clip_strategy":  args.clip_strategy,
        "motion_method":  args.motion_method,
        "curve_method":   args.curve_method,
        "curve_weight":   args.curve_weight,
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

    react_fd, react_path = tempfile.mkstemp(prefix="avsync_react_", suffix=".txt")
    os.close(react_fd)
    try:
        has_react = build_reactive_commands(
            audio_info["curves"], beat_times, beat_strengths, float(audio_info.get("tempo", 0.0)),
            float(audio_info["duration"]), args.fps, args.cut_lead,
            args.pulse_strength, args.react_strength, react_path
        )
        print(f"{label}Building ffmpeg graph...")
        cmd = build_ffmpeg_graph(
            audio_path=audio_path,
            segments=segments,
            chosen=chosen,
            fps=args.fps,
            width=args.width,
            height=args.height,
            crf=args.crf,
            preset=args.preset,
            out_path=str(out_path),
            zoom_depths=zoom_depths,
            zoom_in=zoom_in,
            react_cmds=react_path if has_react else None,
            trail_frames=args.trail_frames,
            trail_decay=args.trail_decay,
            trail_opacity=args.trail_opacity,
            trail_mode=args.trail_mode,
            cut_lead_frames=args.cut_lead
        )

        print(f"{label}Rendering with ffmpeg...")
        run(cmd)
    finally:
        try:
            os.remove(react_path)
        except OSError:
            pass
    print(f"{label}Done -> {out_path}")
