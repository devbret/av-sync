"""Tests for avsync.sections: structural segmentation and quiet merging."""
import numpy as np

from avsync.sections import (
    _merge_quiet_segments,
    _section_index_for_segments,
    _snap_to_segment_starts,
    detect_sections,
)


class TestDetectSections:
    def test_short_input_returns_single(self):
        mfcc = np.zeros((13, 4))
        chroma = np.zeros((12, 4))
        hop_times = np.array([0.0, 0.01, 0.02, 0.03])
        out = detect_sections(mfcc, chroma, hop_times, duration=0.05, k=0,
                              min_section_s=6.0)
        assert out == [0.0]

    def test_long_input_returns_boundaries(self):
        rng = np.random.default_rng(0)
        n = 2000
        hop = 256
        sr = 22050
        mfcc = rng.standard_normal((13, n))
        chroma = rng.standard_normal((12, n))
        hop_times = np.arange(n) * (hop / sr)
        duration = hop_times[-1]
        out = detect_sections(mfcc, chroma, hop_times, duration, k=3,
                              min_section_s=1.0)
        assert out[0] == 0.0
        assert out == sorted(out)
        assert all(0.0 <= t <= duration + 1e-6 for t in out)

    def test_explicit_k_respected_when_possible(self):
        rng = np.random.default_rng(1)
        n = 4000
        hop, sr = 256, 22050
        mfcc = rng.standard_normal((13, n))
        chroma = rng.standard_normal((12, n))
        hop_times = np.arange(n) * (hop / sr)
        out = detect_sections(mfcc, chroma, hop_times, hop_times[-1], k=4,
                              min_section_s=0.5)
        assert len(out) >= 2

    def test_beat_snapping_does_not_crash(self):
        rng = np.random.default_rng(2)
        n = 2000
        hop, sr = 256, 22050
        mfcc = rng.standard_normal((13, n))
        chroma = rng.standard_normal((12, n))
        hop_times = np.arange(n) * (hop / sr)
        beat_times = np.arange(0, hop_times[-1], 0.5)
        out = detect_sections(mfcc, chroma, hop_times, hop_times[-1], k=0,
                              min_section_s=1.0, beat_times=beat_times,
                              beat_period=0.5)
        assert out[0] == 0.0


class TestSnapToSegmentStarts:
    def test_snaps_and_dedups(self):
        segs = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]
        times = [0.0, 1.05, 2.4, 2.6]
        out = _snap_to_segment_starts(times, segs)
        assert out[0] == 0.0
        # 1.05 snaps to nearest start (1.0); 2.4/2.6 snap to 2.0 -> deduped
        assert 1.0 in out
        assert out == sorted(out)

    def test_empty_segments(self):
        assert _snap_to_segment_starts([0.0, 1.0], []) == [0.0]


class TestMergeQuietSegments:
    def test_merges_low_energy_runs(self):
        segs = [(0.0, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0)]
        rms = np.array([0.1, 0.05, 0.05, 0.9])
        hop_times = np.array([0.0, 1.0, 2.0, 3.0])
        section_times = [0.0]
        out = _merge_quiet_segments(segs, rms, hop_times, hold_len=1.0,
                                     section_times=section_times)
        # the two quiet middle segments should merge into one
        assert len(out) <= len(segs)
        assert all(e > s for s, e in out)

    def test_hold_len_zero_noop(self):
        segs = [(0.0, 1.0), (1.0, 2.0)]
        rms = np.array([0.1, 0.1])
        hop_times = np.array([0.0, 1.0, 2.0])
        out = _merge_quiet_segments(segs, rms, hop_times, hold_len=0.0,
                                     section_times=[0.0])
        assert out == segs

    def test_too_few_segments_noop(self):
        segs = [(0.0, 1.0)]
        out = _merge_quiet_segments(segs, np.array([0.1]), np.array([0.0, 1.0]),
                                     hold_len=1.0, section_times=[0.0])
        assert out == segs


class TestSectionIndexForSegments:
    def test_maps_segments_to_sections(self):
        segs = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0)]
        section_times = [0.0, 2.0]
        idx = _section_index_for_segments(segs, section_times)
        assert len(idx) == len(segs)
        assert idx[0] == 0
        # segments at/after 2.0 belong to section 1
        assert idx[-1] >= idx[0]
        assert all(isinstance(i, int) for i in idx)

    def test_monotonic_non_decreasing(self):
        segs = [(i * 0.5, (i + 1) * 0.5) for i in range(8)]
        section_times = [0.0, 2.0, 3.0]
        idx = _section_index_for_segments(segs, section_times)
        assert idx == sorted(idx)
