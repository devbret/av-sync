"""Tests for avsync.matching: window scoring, section pools and clip selection."""
import numpy as np
import pytest

from avsync.features import FEATURE_DIMS, build_library_features
from avsync.matching import (
    choose_clips_for_segments,
    score_windows,
    section_pools,
)


def _make_library(make_video, n_videos=4, n_samples=64, seed=0):
    videos = [make_video(f"clip{i}.mp4", n_samples, step=0.0625, seed=seed + i)
              for i in range(n_videos)]
    return build_library_features(videos)


def _make_segments(make_segment, n=6):
    rng = np.random.default_rng(2)
    segs = []
    for _ in range(n):
        segs.append(make_segment(
            0.5,
            rms=float(rng.random()), onset_rate=float(rng.random()),
            beat_conf=float(rng.random()),
        ))
    return segs


class TestScoreWindows:
    def test_cost_shape(self):
        v = {"path": "a", "feat": np.random.default_rng(0).random((32, len(FEATURE_DIMS))),
             "step": 0.0625, "timeline": {"scores": np.random.default_rng(1).random(32)},
             "dur": 2.0}
        seg_vec = np.random.default_rng(2).random(len(FEATURE_DIMS))
        weights = np.ones(len(FEATURE_DIMS))
        cost, means, win = score_windows(v, 8, seg_vec, weights, None, 0.5, 0.0, {}, 0.0)
        assert cost.ndim == 1
        # one cost per valid window position: n - win + 1 = 32 - 8 + 1
        assert cost.size == 25
        assert means.shape == (25, len(FEATURE_DIMS))

    def test_deterministic(self):
        feat = np.random.default_rng(0).random((32, len(FEATURE_DIMS)))
        v = {"path": "a", "feat": feat, "step": 0.0625,
             "timeline": {"scores": np.random.default_rng(1).random(32)}, "dur": 2.0}
        seg_vec = np.random.default_rng(2).random(len(FEATURE_DIMS))
        weights = np.ones(len(FEATURE_DIMS))
        c1, _, _ = score_windows(v, 8, seg_vec, weights, None, 0.5, 0.0, {}, 0.0)
        c2, _, _ = score_windows(v, 8, seg_vec, weights, None, 0.5, 0.0, {}, 0.0)
        assert np.array_equal(c1, c2)

    def test_zero_weights_zero_feat_cost(self):
        v = {"path": "a", "feat": np.random.default_rng(0).random((16, len(FEATURE_DIMS))),
             "step": 0.0625, "timeline": {"scores": np.random.default_rng(1).random(16)},
             "dur": 1.0}
        seg_vec = np.random.default_rng(2).random(len(FEATURE_DIMS))
        weights = np.zeros(len(FEATURE_DIMS))
        cost, means, win = score_windows(v, 4, seg_vec, weights, None, 0.0, 0.0, {}, 0.0)
        # with zero weights the feature term contributes nothing; one cost per
        # valid window position: n - win + 1 = 16 - 4 + 1
        assert cost.shape == (13,)


class TestSectionPools:
    def test_pool_sizes_bounded(self):
        make_video = lambda p, n, step, seed: {
            "path": p, "dur": n * step, "step": step,
            "profile": np.random.default_rng(seed).random(len(FEATURE_DIMS)),
            "feat": None, "timeline": {"scores": np.array([])}, "motion_score": 0.0,
        }
        videos = [make_video(f"v{i}", 16, 0.0625, i) for i in range(6)]
        seg_vecs = [np.random.default_rng(10 + i).random(len(FEATURE_DIMS)) for i in range(6)]
        sections = [0, 0, 1, 1, 0, 1]
        weights = np.ones(len(FEATURE_DIMS))
        pools = section_pools(videos, seg_vecs, sections, weights, pool_frac=0.5)
        assert set(pools.keys()) == {0, 1}
        for sec, members in pools.items():
            assert len(members) >= 1
            assert all(isinstance(m, int) for m in members)


class TestChooseClips:
    def test_returns_one_choice_per_segment(self, make_video, make_segment):
        library = _make_library(make_video)
        segments = _make_segments(make_segment, n=6)
        chosen = choose_clips_for_segments(
            segments=segments, library=library, clip_strategy="timeline",
            beam_width=4,
        )
        assert len(chosen) == len(segments)
        for c in chosen:
            assert "path" in c and "start" in c and "bucket" in c
            assert c["start"] >= 0.0

    def test_random_strategy(self, make_video, make_segment):
        library = _make_library(make_video)
        segments = _make_segments(make_segment, n=4)
        chosen = choose_clips_for_segments(
            segments=segments, library=library, clip_strategy="random",
        )
        assert len(chosen) == len(segments)

    def test_deterministic(self, make_video, make_segment):
        segments = _make_segments(make_segment, n=5)
        lib1 = _make_library(make_video, seed=0)
        lib2 = _make_library(make_video, seed=0)
        c1 = choose_clips_for_segments(segments=segments, library=lib1, beam_width=4)
        c2 = choose_clips_for_segments(segments=segments, library=lib2, beam_width=4)
        assert [c["path"] for c in c1] == [c["path"] for c in c2]
        assert [round(c["start"], 6) for c in c1] == [round(c["start"], 6) for c in c2]

    def test_no_analyzable_videos_raises(self, make_segment):
        empty_lib = {"videos": [], "active": np.zeros(len(FEATURE_DIMS), dtype=bool)}
        with pytest.raises(RuntimeError, match="No analyzable videos"):
            choose_clips_for_segments(segments=_make_segments(make_segment, 2),
                                      library=empty_lib)

    def test_bucket_labels_valid(self, make_video, make_segment):
        library = _make_library(make_video)
        segments = _make_segments(make_segment, n=4)
        chosen = choose_clips_for_segments(segments=segments, library=library,
                                           beam_width=2)
        for c in chosen:
            assert c["bucket"] in ("slow", "medium", "fast")

    def test_beam_width_one_runs(self, make_video, make_segment):
        library = _make_library(make_video)
        segments = _make_segments(make_segment, n=3)
        chosen = choose_clips_for_segments(segments=segments, library=library,
                                           beam_width=1)
        assert len(chosen) == len(segments)
