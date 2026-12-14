"""Shared pytest fixtures and synthetic-signal helpers.

Adds the repository root to ``sys.path`` so ``import avsync`` works no matter
how pytest is invoked, and provides generators for deterministic synthetic audio
and video used across the test suite.
"""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

# Make the repository root importable (avsync lives one level up from tests/).
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


requires_ffmpeg = pytest.mark.skipif(
    not _ffmpeg_available(), reason="ffmpeg/ffprobe not available"
)


@pytest.fixture
def sr() -> int:
    """Sample rate used by the audio analysis pipeline."""
    return 22050


@pytest.fixture
def click_track(sr):
    """Factory returning a deterministic 120 BPM-ish impulse-train WAV path."""
    def _make(path, bpm=120.0, dur=6.0, sr=None, tone_hz=220.0, amp=0.6):
        sr = sr or 22050
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float64) / sr
        y = np.zeros(n, dtype=np.float64)
        period = 60.0 / bpm
        for bt in np.arange(0.0, dur, period):
            idx = int(bt * sr)
            click_len = int(0.05 * sr)
            end = min(n, idx + click_len)
            if idx >= n:
                break
            env = np.exp(-np.arange(end - idx) / (0.01 * sr))
            y[idx:end] += amp * env * np.sin(2 * np.pi * 60.0 * np.arange(end - idx) / sr)
        if tone_hz:
            y += 0.15 * np.sin(2 * np.pi * tone_hz * t)
        y = np.clip(y, -1.0, 1.0)
        # Write as 16-bit PCM for maximum reader compatibility.
        pcm = (y * 32767.0).astype(np.int16)
        _write_wav(path, pcm, sr)
        return str(path)
    return _make


@pytest.fixture
def make_clip():
    """Factory generating a small synthetic MP4 with ffmpeg (skipped if absent)."""
    def _make(path, dur=2.0, size="160x120", rate=30, pattern="testsrc2"):
        if not _ffmpeg_available():
            pytest.skip("ffmpeg not available")
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"{pattern}=size={size}:rate={rate}:duration={dur}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            pytest.skip(f"could not synthesize clip: {p.stderr[:300]}")
        return str(path)
    return _make


def _write_wav(path, pcm, sr):
    import scipy.io.wavfile as wav
    wav.write(str(path), sr, pcm)


def fake_video_dict(path, n_samples, step=0.0625, seed=0):
    """Build a synthetic analyzed-video dict matching the shape produced by
    video.motion_timeline / features.build_library_features (feat/profile are
    filled in by build_library_features)."""
    rng = np.random.default_rng(seed)
    tl = {
        "scores": rng.random(n_samples),
        "diff": rng.random(n_samples),
        "luma": rng.random(n_samples),
        "contrast": rng.random(n_samples),
        "sat": rng.random(n_samples),
        "edges": rng.random(n_samples),
        "div": rng.random(n_samples),
        "times": np.arange(n_samples, dtype=float) * step,
        "dur": n_samples * step,
    }
    return {
        "path": str(path),
        "dur": n_samples * step,
        "step": step,
        "timeline": tl,
        "motion_score": float(rng.random()),
        "feat": None,
        "profile": None,
    }


def fake_segment(duration, **feature_overrides):
    """Build a minimal segment dict with the feature keys the profiler reads."""
    base = {
        "rms": 0.5, "onset_rate": 2.0, "beat_conf": 0.5,
        "rolloff85_mean": 0.5, "flatness_mean": 0.3, "sub_ratio": 0.4,
        "novelty": 0.5, "onset_std": 0.3, "novelty_std": 0.3,
        "rms_slope": 0.0, "mode_conf": 0.6, "mode": "major",
    }
    base.update(feature_overrides)
    return {"start": 0.0, "end": duration, "duration": duration, "features": base}


@pytest.fixture
def make_video():
    """Fixture returning the fake_video_dict factory."""
    return fake_video_dict


@pytest.fixture
def make_segment():
    """Fixture returning the fake_segment factory."""
    return fake_segment
