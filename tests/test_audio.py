"""Tests for avsync.audio: key/mode estimation and the analysis entry point."""
import numpy as np
import pytest

from avsync.audio import analyze_audio_segments, key_mode_from_chroma

# Krumhansl-Schmuckler-style templates used by key_mode_from_chroma
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


class TestKeyModeFromChroma:
    def test_major_template_returns_major(self):
        mode, conf = key_mode_from_chroma(_MAJOR.copy())
        assert mode == "major"
        assert 0.0 < conf <= 1.0 + 1e-9

    def test_minor_template_returns_minor(self):
        mode, conf = key_mode_from_chroma(_MINOR.copy())
        assert mode == "minor"
        assert 0.0 < conf <= 1.0 + 1e-9

    def test_zero_chroma_does_not_divide_by_zero(self):
        mode, conf = key_mode_from_chroma(np.zeros(12))
        assert mode in ("major", "minor")
        assert np.isfinite(conf)

    def test_confidence_in_unit_interval(self):
        rng = np.random.default_rng(0)
        for _ in range(5):
            c = rng.random(12)
            mode, conf = key_mode_from_chroma(c)
            assert mode in ("major", "minor")
            assert 0.0 <= conf <= 1.0 + 1e-9


class TestAnalyzeAudioSegments:
    def test_smoke_grid_mode(self, click_track, tmp_path):
        path = click_track(str(tmp_path / "click.wav"), bpm=120.0, dur=4.0)
        info = analyze_audio_segments(path, min_seg=0.2, hop=256, n_fft=1024,
                                      segment_mode="grid", bpm=120.0)
        assert info["sr"] == 22050
        assert info["duration"] == pytest.approx(4.0, abs=0.1)
        assert info["tempo"] > 0
        assert len(info["segments"]) >= 1
        assert "curves" in info
        assert "sections" in info
        seg = info["segments"][0]
        assert set(["start", "end", "duration", "features"]).issubset(seg.keys())
        assert "rms" in seg["features"]

    def test_segments_are_ordered_and_in_range(self, click_track, tmp_path):
        path = click_track(str(tmp_path / "click.wav"), bpm=120.0, dur=3.0)
        info = analyze_audio_segments(path, min_seg=0.15, hop=256, n_fft=1024,
                                      segment_mode="grid", bpm=120.0)
        segs = info["segments"]
        starts = [s["start"] for s in segs]
        assert starts == sorted(starts)
        dur = info["duration"]
        for s in segs:
            assert s["start"] >= 0.0
            assert s["end"] <= dur + 1e-6
            assert s["duration"] > 0

    def test_curves_have_expected_keys(self, click_track, tmp_path):
        path = click_track(str(tmp_path / "click.wav"), bpm=120.0, dur=2.0)
        info = analyze_audio_segments(path, min_seg=0.2, hop=256, n_fft=1024,
                                      segment_mode="grid", bpm=120.0)
        curves = info["curves"]
        assert set(["hop_times", "onset_env", "novelty", "rms"]).issubset(curves.keys())
        assert len(curves["hop_times"]) == len(curves["rms"])
