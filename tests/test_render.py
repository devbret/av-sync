"""Tests for avsync.render: envelope computation, filter-graph building and
the chunked render orchestration."""
import math

import numpy as np
import pytest

from avsync import render
from avsync.render import (
    _ff_escape,
    build_chunk_filtergraph,
    build_reactive_commands,
    compute_react_envelopes,
    compute_seg_frames,
    render_video,
    write_react_commands,
)


# ---------------------------------------------------------------- _ff_escape

class TestFfEscape:
    def test_escapes_colon(self):
        assert _ff_escape("a:b") == "a\\:b"

    def test_escapes_single_quote(self):
        assert _ff_escape("it's") == "it\\'s"

    def test_escapes_backslash(self):
        # a single backslash in the input becomes two; with a preceding colon
        # the result is backslash, escaped-colon, doubled-backslash
        assert _ff_escape("a\\b") == "a\\\\b"
        assert _ff_escape("a:\\b") == "a\\:\\\\b"

    def test_empty(self):
        assert _ff_escape("") == ""


# ------------------------------------------------- compute_react_envelopes

class TestReactEnvelopes:
    def test_disabled_returns_none(self):
        sat, bright = compute_react_envelopes(
            {}, np.array([]), np.array([]), 120.0, 4.0, 30, 0, 0.0, 0.0
        )
        assert sat is None and bright is None

    def test_negative_strengths_clamp_to_disabled(self):
        sat, bright = compute_react_envelopes(
            {}, np.array([]), np.array([]), 120.0, 4.0, 30, 0, -1.0, -2.0
        )
        assert sat is None and bright is None

    def test_envelope_lengths(self):
        sat, bright = compute_react_envelopes(
            {}, np.array([]), np.array([]), 120.0, 4.0, 30, 0, 0.15, 0.08
        )
        n_frames = int(math.ceil(4.0 * 30)) + 1
        assert sat is not None and bright is not None
        assert sat.shape == (n_frames,)
        assert bright.shape == (n_frames,)

    def test_pulse_peaks_at_beats_and_decays(self):
        beats = np.array([0.5, 1.5, 2.5])
        strengths = np.array([1.0, 1.0, 1.0])
        sat, _ = compute_react_envelopes(
            {}, beats, strengths, 120.0, 4.0, 30, 0, 0.2, 0.0
        )
        # before the first beat there is nothing to pulse from
        assert sat[0] == pytest.approx(1.0)
        # at/after each beat saturation rises above 1
        beat_frames = [int(round(b * 30)) for b in beats]
        for bf in beat_frames:
            assert sat[bf] > 1.0
        # decay: value some ms after a beat is lower than right at the beat
        assert sat[beat_frames[0] + 5] < sat[beat_frames[0]]
        # envelope stays bounded by 1 + pulse_strength * max(amp factors)
        assert sat.max() <= 1.0 + 0.2 * 1.0 + 1e-9

    def test_beat_strength_scales_pulse(self):
        beats = np.array([0.5])
        strong, _ = compute_react_envelopes({}, beats, np.array([1.0]), 120.0, 4.0, 30, 0, 0.2, 0.0)
        weak, _ = compute_react_envelopes({}, beats, np.array([0.0]), 120.0, 4.0, 30, 0, 0.2, 0.0)
        assert strong.max() > weak.max()

    def test_mismatched_strengths_fall_back_to_ones(self):
        beats = np.array([0.5, 1.5])
        sat, _ = compute_react_envelopes({}, beats, np.array([1.0]), 120.0, 4.0, 30, 0, 0.2, 0.0)
        assert sat is not None
        # should not raise and should produce a pulse
        assert sat.max() > 1.0

    def test_react_brightness_non_negative_and_bounded(self):
        hop_times = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        env = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
        _, bright = compute_react_envelopes(
            {"hop_times": hop_times, "onset_env": env},
            np.array([]), np.array([]), 0.0, 4.0, 30, 0, 0.0, 0.5
        )
        assert bright is not None
        assert bright.min() >= 0.0
        assert bright.max() <= 0.5 + 1e-9

    def test_cut_lead_shifts_audio_time(self):
        beats = np.array([0.5])
        sat0, _ = compute_react_envelopes({}, beats, np.array([]), 120.0, 4.0, 30, 0, 0.2, 0.0)
        sat_l, _ = compute_react_envelopes({}, beats, np.array([]), 120.0, 4.0, 30, 3, 0.2, 0.0)
        # with a positive cut lead the pulse fires one frame earlier in video time
        first0 = int(np.argmax(sat0 > 1.0 + 1e-12))
        firstl = int(np.argmax(sat_l > 1.0 + 1e-12))
        assert firstl <= first0


# --------------------------------------------------- write_react_commands

class TestWriteReactCommands:
    def test_noop_when_disabled(self, tmp_path):
        p = tmp_path / "react.txt"
        write_react_commands(None, None, 30, str(p))
        assert not p.exists()

    def test_line_count_and_offsets(self, tmp_path):
        sat = np.linspace(1.0, 2.0, 100)
        bright = np.linspace(0.0, 1.0, 100)
        p_full = tmp_path / "full.txt"
        p_chunk = tmp_path / "chunk.txt"
        write_react_commands(sat, bright, 30, str(p_full))
        write_react_commands(sat, bright, 30, str(p_chunk), frame_offset=40, count=10)

        full_lines = p_full.read_text().strip().split("\n")
        chunk_lines = p_chunk.read_text().strip().split("\n")
        assert len(full_lines) == 100
        assert len(chunk_lines) == 10

        # chunk line j must equal full line 40+j in envelope values
        def parse(line):
            # "0.016667 [enter] eq@react saturation 1.0000, eq@react brightness 0.0000;"
            sat_v = float(line.split("saturation ")[1].split(",")[0])
            br_v = float(line.split("brightness ")[1].split(";")[0])
            return sat_v, br_v

        for j, line in enumerate(chunk_lines):
            assert parse(line) == pytest.approx(parse(full_lines[40 + j]), abs=1e-9)

    def test_local_time_base(self, tmp_path):
        sat = np.ones(50)
        bright = np.zeros(50)
        p = tmp_path / "react.txt"
        write_react_commands(sat, bright, 10, str(p), frame_offset=10, count=5)
        lines = p.read_text().strip().split("\n")
        # first line: max(0, (0-0.5)/10) = 0 ; second: 0.5/10
        assert lines[0].startswith("0.000000 ")
        assert lines[1].startswith("0.050000 ")

    def test_out_of_range_offset_uses_defaults(self, tmp_path):
        sat = np.ones(5)
        bright = np.zeros(5)
        p = tmp_path / "react.txt"
        write_react_commands(sat, bright, 10, str(p), frame_offset=3, count=5)
        lines = p.read_text().strip().split("\n")
        assert len(lines) == 5
        assert "saturation 1.0000" in lines[-1]


# ------------------------------------------------------ compute_seg_frames

class TestComputeSegFrames:
    def test_total_matches_duration(self):
        segs = [{"duration": 0.5}, {"duration": 0.25}, {"duration": 1.0}]
        frames = compute_seg_frames(segs, fps=10, cut_lead_frames=0)
        assert len(frames) == 3
        assert all(f >= 1 for f in frames)
        # cumulative frame counts track duration*fps within one frame
        assert abs(sum(frames) - 1.75 * 10) <= 1

    def test_cut_lead_shifts_cuts_earlier(self):
        segs = [{"duration": 1.0}] * 4
        f0 = compute_seg_frames(segs, fps=10, cut_lead_frames=0)
        f1 = compute_seg_frames(segs, fps=10, cut_lead_frames=2)
        # each frame count is clamped to >= 1; with a big lead every seg is 1 frame
        assert sum(f1) <= sum(f0)

    def test_negative_cut_lead_clamped(self):
        segs = [{"duration": 0.5}]
        frames = compute_seg_frames(segs, fps=10, cut_lead_frames=-5)
        assert frames == compute_seg_frames(segs, fps=10, cut_lead_frames=0)

    def test_empty(self):
        assert compute_seg_frames([], fps=30) == []


# --------------------------------------------------- build_segment_chain

class TestBuildSegmentChain:
    def _chain(self, **kw):
        defaults = dict(
            input_label="[0:v]", out_label="[v0]", frames=10, fps=30,
            width=160, height=120, zoom_amt=0.02, inward=True, pan_dir="",
            enable_trails=False,
        )
        defaults.update(kw)
        return render.build_segment_chain(**defaults)

    def test_basic_chain_structure(self):
        chains = self._chain()
        assert len(chains) == 1
        s = chains[0]
        assert s.startswith("[0:v]")
        assert s.endswith("[v0]")
        for filt in ("setpts=PTS-STARTPTS", "fps=30", "tpad=", "trim=end_frame=10",
                     "scale=160:120", "crop=160:120", "setsar=1", "zoompan=", "eq="):
            assert filt in s

    def test_zoom_in_vs_out_expression(self):
        zin = self._chain(inward=True)[0]
        zout = self._chain(inward=False)[0]
        assert "1+0.0200*min(1,on/10)" in zin
        assert "1+0.0200*(1-min(1,on/10))" in zout

    def test_pan_fractions(self):
        for pan, expect_x, expect_y in [("", "(0.0)*iw", "(0.0)*ih"),
                                        ("left", "(-0.02)*iw", "(0.0)*ih"),
                                        ("right", "(0.02)*iw", "(0.0)*ih"),
                                        ("up", "(0.0)*iw", "(-0.02)*ih"),
                                        ("down", "(0.0)*iw", "(0.02)*ih")]:
            s = self._chain(pan_dir=pan)[0]
            assert expect_x in s and expect_y in s

    def test_trails_add_blend_chains(self):
        chains = self._chain(enable_trails=True, trail_frames=4, trail_decay=0.5,
                             trail_opacity=0.3, trail_mode="screen")
        joined = ";".join(chains)
        assert "tmix=frames=4" in joined
        assert "blend=all_mode=screen" in joined
        assert "format=gbrp" in joined
        # final chain emits the requested out label
        assert chains[-1].endswith("[v0]")
        # tmix weights follow decay^k
        assert "1.000000 0.500000 0.250000 0.125000" in joined

    def test_frames_clamped_to_one(self):
        chains = self._chain(frames=0)
        assert "trim=end_frame=1" in chains[0]


# ------------------------------------------------ build_chunk_filtergraph

class TestBuildChunkFiltergraph:
    def _segs(self, n, durations=None):
        durations = durations or [0.5] * n
        return [{"duration": d} for d in durations]

    def test_concat_and_vout(self):
        segs = self._segs(3)
        g = build_chunk_filtergraph(segs, [5, 5, 5], 10, 160, 120)
        assert "concat=n=3:v=1:a=0" in g
        assert g.endswith("[vout]")
        assert g.count("zoompan=") == 3

    def test_react_adds_sendcmd(self):
        segs = self._segs(2)
        g = build_chunk_filtergraph(segs, [5, 5], 10, 160, 120,
                                    react_cmds_path="/tmp/react file:x.txt")
        assert "sendcmd=f=" in g
        assert "eq@react=eval=frame" in g
        # colon in the path must be escaped for the filtergraph parser
        assert "\\:" in g

    def test_input_labels_are_chunk_local(self):
        segs = self._segs(2)
        g = build_chunk_filtergraph(segs, [5, 5], 10, 160, 120)
        assert "[0:v]" in g and "[1:v]" in g
        assert "[2:v]" not in g

    def test_trails_propagate(self):
        segs = self._segs(1)
        g = build_chunk_filtergraph(segs, [5], 10, 160, 120, trail_frames=3,
                                    trail_opacity=0.5)
        assert "tmix=frames=3" in g

    def test_trails_disabled_at_one_frame(self):
        segs = self._segs(1)
        g = build_chunk_filtergraph(segs, [5], 10, 160, 120, trail_frames=1)
        assert "tmix" not in g

    def test_trails_disabled_at_zero_opacity(self):
        segs = self._segs(1)
        g = build_chunk_filtergraph(segs, [5], 10, 160, 120, trail_frames=6,
                                    trail_opacity=0.0)
        assert "tmix" not in g

    def test_single_segment_concat(self):
        g = build_chunk_filtergraph([{"duration": 0.5}], [5], 10, 160, 120)
        assert "concat=n=1:v=1:a=0" in g


# -------------------------------------------------------- render_video

class TestRenderVideoValidation:
    def test_empty_segments_raises(self):
        with pytest.raises(RuntimeError, match="No segments"):
            render_video("a.wav", [], [], 30, 160, 120, 28, "ultrafast", "o.mp4")

    def test_mismatched_chosen_raises(self):
        with pytest.raises(RuntimeError, match="mismatch"):
            render_video("a.wav", [{"duration": 1.0}], [], 30, 160, 120,
                         28, "ultrafast", "o.mp4")


# ------------------------------------------- build_reactive_commands (compat)

class TestBuildReactiveCommandsCompat:
    def test_returns_false_when_disabled(self, tmp_path):
        p = tmp_path / "r.txt"
        ok = build_reactive_commands({}, np.array([]), np.array([]), 120.0,
                                      4.0, 30, 0, 0.0, 0.0, str(p))
        assert ok is False
        assert not p.exists()

    def test_returns_true_and_writes_file(self, tmp_path):
        p = tmp_path / "r.txt"
        ok = build_reactive_commands({}, np.array([0.5, 1.5]), np.array([1.0, 1.0]),
                                      120.0, 4.0, 30, 0, 0.15, 0.0, str(p))
        assert ok is True
        assert p.exists()
        assert p.read_text().count("\n") >= 1
