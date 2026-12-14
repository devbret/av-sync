"""Tests for avsync.video: frame prep, motion scoring and timeline extraction."""
import os

import numpy as np
import pytest

from avsync.video import (
    TIMELINE_KEYS,
    _appearance,
    _diff_score,
    _prep,
    _radial_basis,
    motion_timeline,
    score_all_videos,
)


class TestPrep:
    def test_downscales_wide_frame(self):
        frame = np.zeros((100, 640, 3), dtype=np.uint8)
        out = _prep(frame, target_w=320)
        assert out.shape[1] == 320
        assert out.shape[0] <= 100

    def test_narrow_frame_unchanged(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        out = _prep(frame, target_w=320)
        assert out.shape[1] == 100


class TestRadialBasis:
    def test_unit_vectors(self):
        rx, ry = _radial_basis((10, 10))
        mag = np.sqrt(rx * rx + ry * ry)
        # away from the exact center the basis vectors are unit length
        assert np.all(mag[mag > 0] <= 1.0 + 1e-6)

    def test_cached(self):
        a = _radial_basis((8, 8))
        b = _radial_basis((8, 8))
        assert a[0] is b[0]


class TestDiffAndAppearance:
    def test_diff_score_identical_frames_zero(self):
        g = np.zeros((50, 50), dtype=np.uint8)
        assert _diff_score(g, g) == pytest.approx(0.0)

    def test_diff_score_positive_for_change(self):
        a = np.zeros((50, 50), dtype=np.uint8)
        b = np.full((50, 50), 255, dtype=np.uint8)
        assert _diff_score(a, b) > 0

    def test_appearance_ranges(self):
        small = np.random.default_rng(0).integers(0, 256, (50, 50, 3), dtype=np.uint8)
        import cv2
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        luma, contrast, sat, edges = _appearance(small, gray)
        assert 0.0 <= luma <= 1.0
        assert 0.0 <= contrast <= 1.0
        assert 0.0 <= sat <= 1.0
        assert 0.0 <= edges <= 1.0


class TestMotionTimeline:
    def test_timeline_on_synthetic_clip(self, make_clip, tmp_path):
        clip = make_clip(str(tmp_path / "clip.mp4"), dur=1.0, size="160x120", rate=30)
        tl = motion_timeline(clip, step_s=0.1, max_samples=100, method="diff")
        assert tl["dur"] > 0
        assert tl["times"].size > 0
        assert tl["times"].size <= 100
        for k in TIMELINE_KEYS:
            assert k in tl
            assert tl[k].size == tl["times"].size
        assert np.all(tl["scores"] >= 0.0)

    def test_missing_file_returns_empty(self):
        tl = motion_timeline("/nonexistent/clip.mp4")
        assert tl["times"].size == 0
        assert tl["dur"] == 0.0


class TestScoreAllVideos:
    def test_scores_directory(self, make_clip, tmp_path):
        for i in range(2):
            make_clip(str(tmp_path / f"c{i}.mp4"), dur=0.5, size="160x120", rate=30)
        videos = score_all_videos(str(tmp_path), motion_method="diff",
                                  vt_step=0.1, vt_max_samples=50, workers=1)
        assert len(videos) == 2
        for v in videos:
            assert set(["path", "dur", "step", "timeline", "motion_score"]).issubset(v.keys())
            assert v["dur"] > 0

    def test_empty_dir_raises(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(RuntimeError, match="No video files"):
            score_all_videos(str(empty))

    def test_cache_hit_and_invalidation(self, make_clip, tmp_path):
        make_clip(str(tmp_path / "c0.mp4"), dur=0.5, size="160x120", rate=30)
        cache = str(tmp_path / "cache")

        first = score_all_videos(str(tmp_path), vt_step=0.1, vt_max_samples=50,
                                 workers=1, cache_dir=cache)
        assert any(p.endswith(".npz") for p in os.listdir(cache))

        # second run: results served from cache, identical timelines
        second = score_all_videos(str(tmp_path), vt_step=0.1, vt_max_samples=50,
                                  workers=1, cache_dir=cache)
        assert len(second) == 1
        assert np.array_equal(second[0]["timeline"]["scores"], first[0]["timeline"]["scores"])
        assert second[0]["dur"] == first[0]["dur"]

        # changing the analysis parameters must miss the cache
        third = score_all_videos(str(tmp_path), vt_step=0.2, vt_max_samples=50,
                                 workers=1, cache_dir=cache)
        assert len(third) == 1
        assert len(os.listdir(cache)) == 2

    def test_cache_disabled_without_dir(self, make_clip, tmp_path):
        make_clip(str(tmp_path / "c0.mp4"), dur=0.5, size="160x120", rate=30)
        videos = score_all_videos(str(tmp_path), vt_step=0.1, vt_max_samples=50, workers=1)
        assert len(videos) == 1
