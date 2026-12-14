"""Tests for avsync.beats: onset envelope, beat tracking and grid completion."""
import numpy as np
import pytest

from avsync.beats import (
    _beat_strengths,
    _complete_beat_grid,
    superflux_onset_env,
    track_beats,
)


class TestCompleteBeatGrid:
    def test_empty_grid_uses_tempo(self):
        out = _complete_beat_grid(np.array([]), 120.0, 2.0)
        # period 0.5 over 2 s -> beats at 0, 0.5, 1.0, 1.5
        assert out.size >= 3
        diffs = np.diff(out)
        assert np.allclose(diffs, 0.5, atol=1e-6)

    def test_empty_grid_without_tempo_uses_median(self):
        out = _complete_beat_grid(np.array([0.0, 0.25, 0.5]), 0.0, 1.0)
        # falls back to median spacing (0.25) and extends the grid
        assert out.size >= 3
        assert out[0] <= 0.0 + 1e-9

    def test_no_beats_no_tempo_returns_input(self):
        out = _complete_beat_grid(np.array([]), 0.0, 5.0)
        assert out.size == 0

    def test_regular_grid_is_preserved(self):
        bt = np.array([0.0, 0.5, 1.0, 1.5])
        out = _complete_beat_grid(bt, 120.0, 2.0)
        # already on the grid: should not introduce duplicates or drop beats
        assert 0.0 in out
        assert 1.5 in out
        # spacing stays at the beat period where beats exist
        interior = out[(out >= 0.0) & (out <= 1.5)]
        assert np.allclose(np.diff(interior), 0.5, atol=1e-6)

    def test_fills_large_gap(self):
        # a 1.5 s gap at 120 BPM should be filled with the missing beats
        bt = np.array([0.0, 1.5])
        out = _complete_beat_grid(bt, 120.0, 2.0)
        assert 0.5 in out or np.any(np.isclose(out, 0.5))
        assert np.any(np.isclose(out, 1.0))

    def test_filters_out_of_range(self):
        bt = np.array([-1.0, 0.0, 0.5, 99.0])
        out = _complete_beat_grid(bt, 120.0, 2.0)
        assert out.min() >= 0.0
        assert out.max() <= 2.0 + 1e-6

    def test_tiny_period_guard(self):
        # period <= 1e-3 returns the (unique, in-range) input untouched
        bt = np.array([0.0, 0.5])
        out = _complete_beat_grid(bt, 100000.0, 2.0)
        assert out.size == bt.size


class TestBeatStrengths:
    def test_empty_frames(self):
        out = _beat_strengths(np.array([1.0, 2.0]), np.array([], dtype=int))
        assert out.size == 0

    def test_empty_env(self):
        out = _beat_strengths(np.array([]), np.array([0, 1], dtype=int))
        assert out.size == 2
        assert np.all(out == 0.0)

    def test_normalized_to_unit_range(self):
        env = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        frames = np.array([1, 3], dtype=int)
        out = _beat_strengths(env, frames)
        assert out.min() >= 0.0
        assert out.max() <= 1.0
        # the strongest sampled beat maps to ~1
        assert out.max() == pytest.approx(1.0, abs=1e-6)

    def test_frame_indices_clipped(self):
        env = np.array([1.0, 2.0, 3.0])
        frames = np.array([-5, 100], dtype=int)
        out = _beat_strengths(env, frames)
        assert out.size == 2
        assert np.all(np.isfinite(out))


class TestSuperfluxOnsetEnv:
    def test_shape_and_non_negative(self):
        sr, hop, n_fft = 22050, 256, 1024
        y = np.random.default_rng(0).standard_normal(sr)  # 1 s of noise
        env = superflux_onset_env(y, sr, hop, n_fft)
        assert env.ndim == 1
        assert env.size > 0
        assert np.all(env >= 0.0)

    def test_click_train_has_peaks_at_clicks(self):
        sr, hop, n_fft = 22050, 256, 1024
        dur = 4.0
        y = np.zeros(int(sr * dur))
        for bt in np.arange(0.0, dur, 0.5):  # 120 BPM
            idx = int(bt * sr)
            n = int(0.02 * sr)
            y[idx:idx + n] += np.exp(-np.arange(n) / (0.005 * sr))
        env = superflux_onset_env(y, sr, hop, n_fft)
        # envelope should be substantially larger near click onsets than between
        click_frames = [int(bt * sr / hop) for bt in np.arange(0.0, dur, 0.5)]
        click_frames = [min(f, env.size - 1) for f in click_frames if f < env.size]
        near = env[np.array(click_frames)]
        assert near.size > 0
        assert near.mean() > env.mean()


class TestTrackBeats:
    def test_dynamic_tracker_on_synthetic(self):
        # build a clean 120 BPM impulse train directly
        sr, hop = 22050, 256
        dur = 8.0
        y = np.zeros(int(sr * dur))
        for bt in np.arange(0.0, dur, 0.5):
            idx = int(bt * sr)
            n = int(0.03 * sr)
            y[idx:idx + n] += np.exp(-np.arange(n) / (0.008 * sr)) * np.sin(
                2 * np.pi * 80 * np.arange(n) / sr
            )
        env = superflux_onset_env(y, sr, hop, 1024)
        tempo, beat_frames, beat_times = track_beats(
            env, sr, hop, start_bpm=120.0, tempo_min=70.0, tempo_max=180.0,
            tracker="dynamic"
        )
        assert tempo == pytest.approx(120.0, abs=10.0)
        assert beat_frames.size >= 2
        assert beat_times.size == beat_frames.size

    def test_plp_tracker_runs(self):
        sr, hop = 22050, 256
        dur = 6.0
        y = np.zeros(int(sr * dur))
        for bt in np.arange(0.0, dur, 0.5):
            idx = int(bt * sr)
            n = int(0.03 * sr)
            y[idx:idx + n] += np.exp(-np.arange(n) / (0.008 * sr))
        env = superflux_onset_env(y, sr, hop, 1024)
        tempo, beat_frames, beat_times = track_beats(
            env, sr, hop, tracker="plp"
        )
        # plp may fall back to dynamic on failure; just ensure sane output
        assert tempo > 0
        assert beat_frames.size >= 0

    def test_octave_folding_within_bounds(self):
        sr, hop = 22050, 256
        # very fast clicks -> detected tempo may be doubled/halved; folding keeps
        # it within [tempo_min, tempo_max]
        dur = 4.0
        y = np.zeros(int(sr * dur))
        for bt in np.arange(0.0, dur, 0.25):  # 240 BPM
            idx = int(bt * sr)
            n = int(0.02 * sr)
            y[idx:idx + n] += np.exp(-np.arange(n) / (0.005 * sr))
        env = superflux_onset_env(y, sr, hop, 1024)
        tempo, _, _ = track_beats(env, sr, hop, tempo_min=70.0, tempo_max=180.0)
        assert 70.0 - 1e-6 <= tempo <= 180.0 + 1e-6
