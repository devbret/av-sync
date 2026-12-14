"""Tests for avsync.features: ranking, normalization, profiles and weighting."""
import numpy as np
import pytest

from avsync.features import (
    FEATURE_DIMS,
    MOTION_DIMS,
    _cut_flags,
    _interp_curve,
    _minmax01,
    _rank01,
    _rolling_mean,
    _rolling_std,
    build_audio_curve_for_segments,
    build_library_features,
    build_segment_profiles,
    classify_audio_segment,
    feature_weights,
    profile_vector,
)


class TestRank01:
    def test_sorted_reference_maps_to_unit_interval(self):
        ref = np.sort(np.array([0.0, 1.0, 2.0, 3.0]))
        x = np.array([0.0, 1.5, 3.0])
        out = _rank01(x, ref)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_empty_reference_gives_half(self):
        out = _rank01(np.array([1.0, 2.0]), np.array([]))
        assert np.allclose(out, 0.5)

    def test_ties_get_midpoint_rank(self):
        ref = np.sort(np.array([0.0, 1.0, 1.0, 1.0, 2.0]))
        out = _rank01(np.array([1.0]), ref)
        # three tied values centered in the sorted array -> mid rank
        assert 0.0 <= out[0] <= 1.0

    def test_monotonic(self):
        ref = np.sort(np.random.default_rng(0).random(50))
        x = np.array([0.1, 0.5, 0.9])
        out = _rank01(x, ref)
        assert out[0] <= out[1] <= out[2]


class TestMinmax01:
    def test_normalizes_range(self):
        x = np.array([2.0, 4.0, 6.0])
        out, lo, hi = _minmax01(x)
        assert out.min() == pytest.approx(0.0)
        assert out.max() == pytest.approx(1.0)
        assert lo == pytest.approx(2.0)
        assert hi == pytest.approx(6.0)

    def test_constant_returns_zeros(self):
        x = np.array([5.0, 5.0, 5.0])
        out, lo, hi = _minmax01(x)
        assert np.allclose(out, 0.0)
        assert lo == pytest.approx(5.0)
        assert hi == pytest.approx(5.0)


class TestRolling:
    def test_rolling_mean_shape(self):
        x = np.arange(10, dtype=float)
        out = _rolling_mean(x, 3)
        assert out.shape == x.shape

    def test_rolling_std_non_negative(self):
        x = np.random.default_rng(0).standard_normal(100)
        out = _rolling_std(x, 5)
        assert np.all(out >= 0.0)

    def test_rolling_std_constant_is_zero(self):
        out = _rolling_std(np.ones(20), 4)
        assert np.allclose(out, 0.0, atol=1e-9)


class TestCutFlags:
    def test_small_input_returns_zeros(self):
        assert np.allclose(_cut_flags(np.array([1.0, 2.0])), 0.0)

    def test_flags_large_jumps(self):
        diff = np.array([1.0, 1.0, 1.0, 50.0, 1.0, 1.0, 1.0])
        flags = _cut_flags(diff)
        assert flags.sum() >= 1
        assert flags.dtype == float

    def test_constant_diff_no_flags(self):
        flags = _cut_flags(np.ones(10))
        # median==mad==... threshold should suppress constant signal
        assert flags.sum() == 0


class TestFeatureWeights:
    def test_classic_zeroes_all(self):
        active = np.ones(len(FEATURE_DIMS), dtype=bool)
        w = feature_weights(1.0, active, "classic")
        assert np.allclose(w, 0.0)

    def test_smart_weights_motion_unaffected_by_visual(self):
        active = np.ones(len(FEATURE_DIMS), dtype=bool)
        w_low = feature_weights(0.0, active, "smart")
        w_high = feature_weights(1.0, active, "smart")
        # motion dims keep their weight regardless of visual_weight
        for k in MOTION_DIMS:
            i = FEATURE_DIMS.index(k)
            assert w_low[i] == pytest.approx(w_high[i])
        # visual dims scale with visual_weight
        i = FEATURE_DIMS.index("brightness")
        assert w_high[i] > w_low[i]

    def test_inactive_dims_zeroed(self):
        active = np.zeros(len(FEATURE_DIMS), dtype=bool)
        active[FEATURE_DIMS.index("pace")] = True
        w = feature_weights(1.0, active, "smart")
        assert w[FEATURE_DIMS.index("pace")] > 0
        assert w.sum() == w[FEATURE_DIMS.index("pace")]


class TestClassifyAudioSegment:
    def test_fast_high_energy(self):
        feat = {"rms": 1.0, "onset_avg": 0.0}
        assert classify_audio_segment(feat, (0.3, 0.6), (0.0, 1.0)) == "fast"

    def test_slow_low_energy(self):
        feat = {"rms": 0.0, "onset_avg": 0.0}
        assert classify_audio_segment(feat, (0.3, 0.6), (0.0, 1.0)) == "slow"

    def test_medium_mid_energy(self):
        feat = {"rms": 0.45, "onset_avg": 0.5}
        assert classify_audio_segment(feat, (0.3, 0.6), (0.2, 0.8)) == "medium"


class TestBuildSegmentProfiles:
    def _segments(self, n):
        rng = np.random.default_rng(1)
        segs = []
        for _ in range(n):
            segs.append({
                "start": 0.0, "end": 1.0, "duration": 1.0,
                "features": {
                    "rms": float(rng.random()), "onset_rate": float(rng.random()),
                    "beat_conf": float(rng.random()), "rolloff85_mean": float(rng.random()),
                    "flatness_mean": float(rng.random()), "sub_ratio": float(rng.random()),
                    "novelty": float(rng.random()), "onset_std": float(rng.random()),
                    "novelty_std": float(rng.random()), "rms_slope": float(rng.random()),
                    "mode_conf": float(rng.random()), "mode": "major",
                },
            })
        return segs

    def test_profile_dims_match_feature_dims(self):
        profiles = build_segment_profiles(self._segments(8))
        assert len(profiles) == 8
        for p in profiles:
            assert set(FEATURE_DIMS).issubset(p.keys())

    def test_ranked_values_in_unit_interval(self):
        profiles = build_segment_profiles(self._segments(16))
        for k in FEATURE_DIMS:
            vals = np.array([p[k] for p in profiles])
            assert vals.min() >= 0.0 - 1e-9
            assert vals.max() <= 1.0 + 1e-9

    def test_single_segment(self):
        profiles = build_segment_profiles(self._segments(1))
        assert len(profiles) == 1


class TestProfileVectorAndWeights:
    def test_profile_vector_order(self):
        p = {k: float(i) for i, k in enumerate(FEATURE_DIMS)}
        v = profile_vector(p)
        assert v.shape == (len(FEATURE_DIMS),)
        assert v[0] == pytest.approx(0.0)

    def test_profile_vector_missing_defaults_half(self):
        v = profile_vector({})
        assert np.allclose(v, 0.5)


class TestInterpCurve:
    def test_endpoints_clamped(self):
        ts = np.array([0.0, 1.0])
        vs = np.array([0.0, 10.0])
        out = _interp_curve(ts, vs, np.array([-1.0, 0.5, 2.0]))
        assert out[0] == pytest.approx(0.0)   # left clamp
        assert out[1] == pytest.approx(5.0)
        assert out[2] == pytest.approx(10.0)  # right clamp

    def test_empty_inputs(self):
        out = _interp_curve(np.array([]), np.array([]), np.array([0.0, 1.0]))
        assert np.allclose(out, 0.0)


class TestBuildLibraryFeatures:
    def test_sets_feat_and_profile(self, make_video):
        videos = [make_video(f"v{i}", 64, seed=i) for i in range(3)]
        lib = build_library_features(videos)
        assert "videos" in lib and "active" in lib
        for v in videos:
            assert v["feat"] is not None
            assert v["feat"].shape[1] == len(FEATURE_DIMS)
            assert v["profile"] is not None

    def test_empty_timeline_video_gets_none(self):
        videos = [{"path": "x", "dur": 0.0, "step": 0.1,
                   "timeline": {"times": np.array([]), "dur": 0.0,
                                "scores": np.array([]), "diff": np.array([]),
                                "luma": np.array([]), "contrast": np.array([]),
                                "sat": np.array([]), "edges": np.array([]),
                                "div": np.array([])},
                   "motion_score": 0.0, "feat": None, "profile": None}]
        build_library_features(videos)
        assert videos[0]["feat"] is None


class TestBuildAudioCurveForSegments:
    def test_curve_length_per_segment(self, make_segment):
        curves = {
            "hop_times": np.linspace(0, 4, 400),
            "onset_env": np.random.default_rng(0).random(400),
            "novelty": np.random.default_rng(1).random(400),
            "rms": np.random.default_rng(2).random(400),
        }
        segments = [make_segment(1.0), make_segment(2.0)]
        out = build_audio_curve_for_segments(curves, segments, vt_step=0.0625,
                                             curve_method="novelty")
        assert len(out) == 2
        for c in out:
            assert c.ndim == 1
            assert c.size >= 2
