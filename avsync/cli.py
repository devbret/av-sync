import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from .config import Config
from .ffmpeg import has_ffmpeg
from .video import score_all_videos
from .features import FEATURE_DIMS, build_library_features
from .pipeline import find_audio_files, process_one

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Beat/onset-synced visual editor using ffmpeg (no MoviePy). "
                    "Run with no arguments to render every audio file in ./input "
                    "against ./videos, writing one video per track to ./output."
    )
    ap.add_argument("--audio", default=None,
                    help="Single audio file to render. If omitted, every audio file "
                         "in --input-dir is rendered (one output video each).")
    ap.add_argument("--input-dir", "--input_dir", dest="input_dir", default="input",
                    help="Directory scanned for audio files when --audio is omitted (default: input).")
    ap.add_argument("--videos-dir", "--videos_dir", dest="videos_dir", default="videos",
                    metavar="VIDEOS_DIR",
                    help="Directory of source video clips (default: videos).")
    ap.add_argument("--out", default=None,
                    help="Output path (single-file mode only). In batch mode one file "
                         "per input is written to --out-dir.")
    ap.add_argument("--out-dir", "--out_dir", dest="out_dir", default="output",
                    help="Directory for rendered videos and manifests (default: output).")

    ap.add_argument("--segment-mode", choices=["beats", "auto", "onsets", "bars", "grid"], default="beats",
                    help="'beats' cuts on every detected beat, refined to the nearest onset (default). "
                         "'auto'/'onsets' cut on onsets, 'bars' on downbeats, 'grid' on a fixed --bpm grid.")
    ap.add_argument("--bpm",    type=float, default=0.0,
                    help="Required for segment-mode=grid; in grid mode the beat pulse follows this grid too.")
    ap.add_argument("--subdiv", type=int,   default=1,   help="For beats/grid modes: cuts per beat (1=every beat, 2=half-beats, 4=quarter-beats).")
    ap.add_argument("--beat-refine-ms", type=float, default=60.0,
                    help="In beats mode, move each beat cut onto the nearest onset peak within this many ms (0 disables).")

    ap.add_argument("--min-seg",          type=float, default=0.20,
                    help="Minimum segment length (s). Lower = tighter, faster cuts (default: 0.20).")
    ap.add_argument("--hop",              type=int,   default=256)
    ap.add_argument("--n-fft",            type=int,   default=1024, help="FFT size (default 1024; use 2048 for higher freq resolution).")
    ap.add_argument("--percussive-boost", type=float, default=1.0)

    ap.add_argument("--onset-delta",    type=float, default=0.08)
    ap.add_argument("--onset-pre-max",  type=int,   default=12)
    ap.add_argument("--onset-post-max", type=int,   default=12)
    ap.add_argument("--onset-pre-avg",  type=int,   default=50)
    ap.add_argument("--onset-post-avg", type=int,   default=50)
    ap.add_argument("--onset-backtrack", action=argparse.BooleanOptionalAction, default=True,
                    help="Backtrack onsets to the local energy minimum (attack start) for tighter cuts. On by default; use --no-onset-backtrack to disable.")

    ap.add_argument("--start-bpm",   type=float, default=120.0, help="Tempo prior for beat tracking.")
    ap.add_argument("--tempo-min",   type=float, default=70.0,  help="Lower bound for tempo octave correction.")
    ap.add_argument("--tempo-max",   type=float, default=180.0, help="Upper bound for tempo octave correction.")
    ap.add_argument("--beat-tracker", choices=["dynamic", "plp"], default="dynamic",
                    help="'dynamic' = beat_track with octave correction; 'plp' follows tempo drift.")
    ap.add_argument("--snap", action=argparse.BooleanOptionalAction, default=True,
                    help="Snap onset/bar cut points onto the beat grid. On by default.")
    ap.add_argument("--snap-tol-beats", type=float, default=0.5,
                    help="Max distance (in beats) a cut may be moved to reach a beat.")
    ap.add_argument("--beats-per-bar",  type=int, default=4, help="Beats per bar for downbeat detection / bars mode.")
    ap.add_argument("--cut-lead", type=int, default=1,
                    help="Shift cuts this many frames earlier so the new shot leads the beat.")

    ap.add_argument("--sections",   type=int,   default=0,
                    help="Number of musical sections to detect from timbre and harmony (0 = auto from duration).")
    ap.add_argument("--quiet-hold", type=float, default=0.0,
                    help="Opt-in: merge cuts in quiet passages into holds up to this many beats long. "
                         "Default 0 keeps every cut, so each beat interval gets its own clip.")

    ap.add_argument("--f0", action="store_true",
                    help="Enable F0/pitch analysis (adds voiced_pct & f0_median_hz features; slow).")

    ap.add_argument("--clip-strategy",    choices=["timeline", "random"], default="timeline",
                    help="'timeline' matches clip windows to each segment's features; 'random' picks random windows and keeps only structure and diversity rules.")
    ap.add_argument("--vt-step",          type=float, default=0.0625,
                    help="Video motion timeline step (s). Keep well below the typical cut length so "
                         "curve matching has several points per segment (default: 0.0625).")
    ap.add_argument("--vt-max-samples",   type=int,   default=1200)
    ap.add_argument("--motion-method",    choices=["flow", "diff"], default="diff",
                    help="Motion scoring method. 'diff' is ~20x faster; 'flow' also measures zoom direction for matching rising/falling energy.")
    ap.add_argument("--workers",          type=int, default=0,
                    help="Parallel processes for video scoring (0 = all CPU cores).")
    ap.add_argument("--clip-jitter",      type=float, default=0.10)
    ap.add_argument("--no-reuse",         type=float, default=1.25)
    ap.add_argument("--diversity-cooldown", type=int, default=3,
                    help="Minimum distinct sources between reuses (lower bound when --min-source-gap is auto).")
    ap.add_argument("--min-source-gap",   type=int, default=0,
                    help="Min distinct sources that must intervene before a source repeats. 0 = auto (~half the library).")
    ap.add_argument("--clip-topk",        type=int, default=4,
                    help="Best non-overlapping windows kept per source as match candidates for each segment.")
    ap.add_argument("--reuse-penalty",    type=float, default=0.30,
                    help="Match-score penalty per prior use of a source, so unused clips win close matches (0 disables).")
    ap.add_argument("--pairing",          choices=["classic", "smart"], default="smart",
                    help="'smart' matches audio and video features; 'classic' uses only curve shape, structure and diversity.")
    ap.add_argument("--beam-width",       type=int, default=8,
                    help="Hypotheses kept while matching clips to segments (1 = greedy).")
    ap.add_argument("--impact-weight",    type=float, default=0.25,
                    help="Reward for windows whose motion rises in the first 100 ms after the cut (0 disables).")
    ap.add_argument("--visual-weight",    type=float, default=1.0,
                    help="Weight of brightness, texture, color and cut-rate matching relative to motion (0 = motion only).")
    ap.add_argument("--pool-frac",        type=float, default=0.5,
                    help="Fraction of the library preferred within each musical section (1 = no section pools).")

    ap.add_argument("--curve-method", choices=["novelty", "onset", "rms"], default="novelty")
    ap.add_argument("--curve-weight", type=float, default=0.60,
                    help="0..1 weight for curve correlation vs feature match.")
    ap.add_argument("--align-weight", type=float, default=0.30,
                    help="Weight for aligning the clip's motion peak to the segment's musical accent (0 disables).")

    ap.add_argument("--fps",    type=int, default=60,
                    help="Output frame rate. 60 halves cut-timing jitter versus 30 at roughly double the encode time (default: 60).")
    ap.add_argument("--width",  type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--crf",    type=int, default=18)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--manifest", default=None)

    ap.add_argument("--no-cache", action="store_true",
                    help="Disable the video-analysis cache. By default, per-clip motion "
                         "timelines are cached in --cache-dir and reused across runs "
                         "(invalidated automatically when a source file changes).")
    ap.add_argument("--cache-dir", default=None,
                    help="Directory for the video-analysis cache (default: .avsync_cache "
                         "in the current directory).")

    ap.add_argument("--pulse-strength", type=float, default=0.15,
                    help="Saturation pulse on each detected beat: one-frame attack, third-of-a-beat decay, "
                         "amplitude scaled by beat strength (0 disables; default: 0.15).")
    ap.add_argument("--react-strength", type=float, default=0.08,
                    help="Per-frame brightness lift following the audio onset envelope with a 120 ms release. "
                         "Keep below 0.10 to stay under the luminance flash threshold (0 disables; default: 0.08).")
    ap.add_argument("--trail-frames",   type=int,   default=6)
    ap.add_argument("--trail-decay",    type=float, default=0.70)
    ap.add_argument("--trail-opacity",  type=float, default=0.35)
    ap.add_argument("--trail-mode",     choices=["screen", "lighten", "addition", "overlay"], default="screen")

    ap.add_argument("--render-chunk-size", "--render_chunk_size", dest="render_chunk_size",
                    type=int, default=32,
                    help="Source clips decoded per ffmpeg render pass. Chunking bounds peak RAM "
                         "(each pass holds only this many clips open); lower = less memory, slightly "
                         "more process overhead. 0 renders everything in a single pass. Default: 32.")
    return ap

def main(argv: Optional[List[str]] = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    has_ffmpeg()
    cfg = Config.from_args(args)
    if args.audio:
        audio_files = [args.audio]
    else:
        audio_files = find_audio_files(args.input_dir)
        if not audio_files:
            raise RuntimeError(
                f"No audio files found in '{args.input_dir}'. Add one "
                f"(e.g. {args.input_dir}/song.mp3) or pass --audio PATH."
            )
        print(f"Found {len(audio_files)} audio file(s) in '{args.input_dir}'.")

    single = len(audio_files) == 1
    if args.out and not single:
        print(f"Note: --out is ignored in batch mode; writing one file per input to '{args.out_dir}'.")

    jobs: List[Tuple[str, Path]] = []
    for af in audio_files:
        if single and args.out:
            out_path = Path(args.out)
        else:
            out_path = Path(args.out_dir) / (Path(af).stem + ".mp4")
        jobs.append((af, out_path))

    print("Analyzing candidate videos...")
    workers = args.workers if args.workers and args.workers > 0 else None
    cache_dir = None
    if not args.no_cache:
        cache_dir = args.cache_dir if args.cache_dir else ".avsync_cache"
    videos = score_all_videos(
        args.videos_dir,
        motion_method=cfg.motion_method,
        vt_step=cfg.vt_step,
        vt_max_samples=args.vt_max_samples,
        workers=workers,
        cache_dir=cache_dir
    )
    library = build_library_features(videos)
    active  = [k for k, a in zip(FEATURE_DIMS, library["active"]) if a]
    print(f"Library: {len(videos)} clip(s); matching on {', '.join(active)}.")

    failures = 0
    for i, (audio_path, out_path) in enumerate(jobs, start=1):
        label = f"[{i}/{len(jobs)}] " if len(jobs) > 1 else ""
        manifest_path = Path(args.manifest) if (args.manifest and single) else None
        try:
            process_one(audio_path, out_path, cfg, library,
                        manifest_path=manifest_path, label=label)
        except Exception as e:
            if single:
                raise
            failures += 1
            print(f"{label}ERROR processing {audio_path}: {e}")

    if single:
        print("All done.")
    else:
        rendered = len(jobs) - failures
        print(f"All done. Rendered {rendered}/{len(jobs)} video(s) to '{args.out_dir}'.")
        if failures:
            sys.exit(1)
