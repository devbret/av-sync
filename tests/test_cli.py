"""Tests for the CLI surface: argument parsing defaults and audio discovery."""

from avsync.cli import build_parser
from avsync.pipeline import AUDIO_EXTS, find_audio_files


class TestBuildParser:
    def test_defaults(self):
        args = build_parser().parse_args([])
        assert args.segment_mode == "beats"
        assert args.fps == 60
        assert args.width == 1280
        assert args.height == 720
        assert args.min_seg == 0.20
        assert args.render_chunk_size == 32
        assert args.beat_tracker == "dynamic"
        assert args.clip_strategy == "timeline"
        assert args.audio is None
        assert args.input_dir == "input"
        assert args.out_dir == "output"

    def test_render_chunk_size_override(self):
        args = build_parser().parse_args(["--render-chunk-size", "4"])
        assert args.render_chunk_size == 4

    def test_render_chunk_size_underscore_alias(self):
        args = build_parser().parse_args(["--render_chunk_size", "8"])
        assert args.render_chunk_size == 8

    def test_audio_single_mode(self):
        args = build_parser().parse_args(["--audio", "song.wav"])
        assert args.audio == "song.wav"

    def test_onset_backtrack_toggle(self):
        assert build_parser().parse_args([]).onset_backtrack is True
        assert build_parser().parse_args(["--no-onset-backtrack"]).onset_backtrack is False


class TestFindAudioFiles:
    def test_finds_supported_extensions(self, tmp_path):
        for ext in AUDIO_EXTS:
            (tmp_path / f"track{ext}").write_bytes(b"")
        found = find_audio_files(str(tmp_path))
        assert len(found) == len(AUDIO_EXTS)
        assert found == sorted(found)

    def test_ignores_unsupported(self, tmp_path):
        (tmp_path / "notes.txt").write_text("hi")
        (tmp_path / "video.mp4").write_bytes(b"")
        assert find_audio_files(str(tmp_path)) == []

    def test_missing_dir_returns_empty(self, tmp_path):
        assert find_audio_files(str(tmp_path / "nope")) == []

    def test_case_insensitive_suffix(self, tmp_path):
        (tmp_path / "SONG.WAV").write_bytes(b"")
        assert len(find_audio_files(str(tmp_path))) == 1
