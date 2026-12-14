"""Typed configuration for the render pipeline.

The argparse namespace produced by :func:`avsync.cli.build_parser` contains
both CLI plumbing (paths, output locations) and the numeric tuning knobs the
pipeline actually consumes. :class:`Config` holds only the latter, so the
pipeline no longer depends on the argparse object shape.
"""
from dataclasses import dataclass, fields
from typing import Any


@dataclass(frozen=True)
class Config:
    """Every tuning knob consumed by the audio analysis, clip matching and
    render stages. Defaults mirror :func:`avsync.cli.build_parser`."""

    # Audio analysis / segmentation
    min_seg: float = 0.20
    hop: int = 256
    n_fft: int = 1024
    percussive_boost: float = 1.0
    segment_mode: str = "beats"
    onset_delta: float = 0.08
    onset_pre_max: int = 12
    onset_post_max: int = 12
    onset_pre_avg: int = 50
    onset_post_avg: int = 50
    onset_backtrack: bool = True
    bpm: float = 0.0
    subdiv: int = 1
    f0: bool = False
    start_bpm: float = 120.0
    tempo_min: float = 70.0
    tempo_max: float = 180.0
    beat_tracker: str = "dynamic"
    snap: bool = True
    snap_tol_beats: float = 0.5
    beats_per_bar: int = 4
    sections: int = 0
    quiet_hold: float = 0.0
    beat_refine_ms: float = 60.0

    # Clip matching
    clip_strategy: str = "timeline"
    curve_method: str = "novelty"
    vt_step: float = 0.0625
    no_reuse: float = 1.25
    clip_jitter: float = 0.10
    diversity_cooldown: int = 3
    pairing: str = "smart"
    curve_weight: float = 0.60
    align_weight: float = 0.30
    min_source_gap: int = 0
    clip_topk: int = 4
    reuse_penalty: float = 0.30
    beam_width: int = 8
    visual_weight: float = 1.0
    pool_frac: float = 0.5
    impact_weight: float = 0.25

    # Video analysis
    motion_method: str = "diff"

    # Render
    cut_lead: int = 1
    fps: int = 60
    width: int = 1280
    height: int = 720
    crf: int = 18
    preset: str = "medium"
    pulse_strength: float = 0.15
    react_strength: float = 0.08
    trail_frames: int = 6
    trail_decay: float = 0.70
    trail_opacity: float = 0.35
    trail_mode: str = "screen"
    render_chunk_size: int = 32

    # Paths recorded in the manifest
    videos_dir: str = "videos"

    @classmethod
    def from_args(cls, args: Any) -> "Config":
        """Build a Config from an argparse namespace (or any object), keeping
        only the fields defined here and ignoring CLI plumbing."""
        names = {f.name for f in fields(cls)}
        return cls(**{name: getattr(args, name) for name in names if hasattr(args, name)})

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}
