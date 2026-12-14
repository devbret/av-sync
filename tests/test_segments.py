"""Tests for avsync.segments: min-length merging, beat snapping and segment
selection modes."""
import numpy as np
import pytest

from avsync.segments import _merge_min_seg, _snap_segments, choose_segments


class TestMergeMinSeg:
    def test_merges_short_segments_forward(self):
        segs = [(0.0, 0.1), (0.1, 0.2), (0.2, 1.0)]
        out = _merge_min_seg(segs, 0.2, 1.0)
        # first two merge into (0.0, 0.2); third is long enough on its own
        assert out == [(0.0, 0.2), (0.2, 1.0)]

    def test_keeps_long_segments(self):
        segs = [(0.0, 0.5), (0.5, 1.0)]
        out = _merge_min_seg(segs, 0.2, 1.0)
        assert out == segs

    def test_clips_to_duration_bounds(self):
        segs = [(-0.5, 0.3), (0.3, 2.0)]
        out = _merge_min_seg(segs, 0.1, 1.5)
        assert out[0][0] >= 0.0
        assert out[-1][1] <= 1.5 + 1e-9

    def test_drops_degenerate(self):
        segs = [(0.5, 0.5), (0.0, 1.0)]
        out = _merge_min_seg(segs, 0.1, 1.0)
        assert all(e > s for s, e in out)

    def test_trailing_short_segment_absorbed(self):
        segs = [(0.0, 0.8), (0.8, 0.9)]
        out = _merge_min_seg(segs, 0.2, 1.0)
        # trailing 0.1 s segment folds into the previous one
        assert len(out) == 1
        assert out[0] == (0.0, 0.9)

    def test_single_segment_passthrough(self):
        segs = [(0.0, 1.0)]
        assert _merge_min_seg(segs, 0.2, 1.0) == segs

    def test_empty(self):
        assert _merge_min_seg([], 0.2, 1.0) == []


class TestSnapSegments:
    def test_snaps_within_tolerance(self):
        segs = [(0.0, 0.49), (0.49, 1.0)]
        beats = np.array([0.0, 0.5, 1.0])
        out = _snap_segments(segs, beats, tol_s=0.05, duration=1.0)
        # interior boundary 0.49 should snap to 0.5
        boundaries = [s for s, _ in out] + [out[-1][1]]
        assert any(abs(b - 0.5) < 1e-9 for b in boundaries)

    def test_no_snapping_beyond_tolerance(self):
        segs = [(0.0, 0.3), (0.3, 1.0)]
        beats = np.array([0.0, 0.5, 1.0])
        out = _snap_segments(segs, beats, tol_s=0.01, duration=1.0)
        # 0.3 is far from any beat; must stay put
        assert any(abs(s - 0.3) < 1e-9 for s, _ in out)

    def test_no_beats_passthrough(self):
        segs = [(0.0, 0.5), (0.5, 1.0)]
        assert _snap_segments(segs, np.array([]), tol_s=0.1, duration=1.0) == segs

    def test_single_segment_passthrough(self):
        segs = [(0.0, 1.0)]
        assert _snap_segments(segs, np.array([0.0, 0.5]), tol_s=0.1, duration=1.0) == segs

    def test_result_is_sorted_and_contiguous(self):
        segs = [(0.0, 0.4), (0.4, 0.6), (0.6, 1.0)]
        beats = np.array([0.0, 0.5, 1.0])
        out = _snap_segments(segs, beats, tol_s=0.15, duration=1.0)
        starts = [s for s, _ in out]
        assert starts == sorted(starts)
        for (s0, e0), (s1, _) in zip(out, out[1:]):
            assert e0 == pytest.approx(s1, abs=1e-9)


class TestChooseSegmentsGrid:
    def _args(self, y_len, sr=22050, **kw):
        base = dict(
            y=np.zeros(y_len), sr=sr, hop=256, n_fft=1024, min_seg=0.2,
            mode="grid", onset_kwargs={},
        )
        base.update(kw)
        return base

    def test_grid_mode_hits_bpm(self):
        sr = 22050
        y = np.zeros(int(4.0 * sr))
        segs, duration = choose_segments(**self._args(
            y_len=y.size, sr=sr, bpm=120.0, subdiv=2, min_seg=0.2
        ))
        assert duration == pytest.approx(4.0, abs=1e-6)
        # every cut lands on the 0.25 s grid (subdiv=2 at 120 BPM)
        for s, e in segs:
            assert s >= 0.0
            assert e <= duration + 1e-6
            assert e > s
        starts = [s for s, _ in segs]
        assert starts[0] == pytest.approx(0.0, abs=1e-6)
        # grid spacing should be ~0.25 s where not merged
        diffs = np.diff(starts)
        assert np.all(diffs >= 0.25 - 1e-6)

    def test_grid_mode_requires_bpm(self):
        with pytest.raises(RuntimeError, match="bpm"):
            choose_segments(**self._args(y_len=22050, sr=22050, bpm=0.0))

    def test_grid_subdiv_increases_cut_density(self):
        sr = 22050
        y = np.zeros(int(4.0 * sr))
        segs1, _ = choose_segments(**self._args(y_len=y.size, sr=sr, bpm=120.0, subdiv=1, min_seg=0.1))
        segs4, _ = choose_segments(**self._args(y_len=y.size, sr=sr, bpm=120.0, subdiv=4, min_seg=0.1))
        assert len(segs4) > len(segs1)


class TestChooseSegmentsBeatsModes:
    @pytest.fixture
    def click_audio(self):
        sr = 22050
        dur = 6.0
        y = np.zeros(int(sr * dur))
        for bt in np.arange(0.0, dur, 0.5):  # 120 BPM
            idx = int(bt * sr)
            n = int(0.03 * sr)
            y[idx:idx + n] += np.exp(-np.arange(n) / (0.008 * sr))
        return y, sr

    def _base(self, y, sr, **kw):
        base = dict(
            y=y, sr=sr, hop=256, n_fft=1024, min_seg=0.15, mode="beats",
            onset_kwargs=dict(delta=0.08, pre_max=12, post_max=12,
                              pre_avg=50, post_avg=50, backtrack=True),
        )
        base.update(kw)
        return base

    def test_segments_are_valid_partition(self, click_audio):
        y, sr = click_audio
        segs, duration = choose_segments(**self._base(y, sr))
        assert duration == pytest.approx(len(y) / sr, abs=1e-6)
        assert len(segs) >= 1
        # contiguous, ordered, in range
        assert segs[0][0] == pytest.approx(0.0, abs=1e-6)
        assert segs[-1][1] <= duration + 1e-6
        for (s0, e0), (s1, e1) in zip(segs, segs[1:]):
            assert e0 == pytest.approx(s1, abs=1e-6)
            assert e1 > s1

    @pytest.mark.parametrize("mode", ["beats", "onsets", "bars", "auto"])
    def test_modes_produce_segments(self, click_audio, mode):
        y, sr = click_audio
        segs, duration = choose_segments(**self._base(y, sr, mode=mode))
        assert len(segs) >= 1
        assert all(e > s for s, e in segs)
        assert segs[0][0] >= 0.0

    def test_min_seg_enforced(self, click_audio):
        y, sr = click_audio
        segs, _ = choose_segments(**self._base(y, sr, min_seg=0.3))
        # after merging, no segment should be shorter than min_seg unless it is
        # the only one covering the tail
        short = [(s, e) for s, e in segs if (e - s) < 0.3 - 1e-6]
        assert len(short) <= 1
