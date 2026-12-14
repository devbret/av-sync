"""End-to-end pipeline tests. These invoke the real ffmpeg backend, so the
whole module is skipped when ffmpeg/ffprobe are unavailable."""
import json
import shutil
import subprocess

import pytest

from avsync.cli import main

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not available",
)

pytestmark = requires_ffmpeg


def _ffprobe(path):
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-show_entries", "stream=codec_type", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


@pytest.fixture
def media(tmp_path, click_track, make_clip):
    audio = click_track(str(tmp_path / "song.wav"), bpm=120.0, dur=4.0)
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir(exist_ok=True)
    clips = [make_clip(str(videos_dir / f"c{i}.mp4"), dur=1.0,
                       size="160x120", rate=30) for i in range(2)]
    return audio, clips, str(videos_dir)


class TestEndToEnd:
    @pytest.mark.parametrize("chunk_size", [0, 1, 3])
    def test_renders_video_with_audio(self, media, tmp_path, chunk_size, capsys):
        audio, clips, videos_dir = media
        out_mp4 = tmp_path / "out.mp4"
        main([
            "--audio", audio,
            "--videos-dir", videos_dir,
            "--out", str(out_mp4),
            "--fps", "15", "--width", "160", "--height", "120",
            "--crf", "28", "--preset", "ultrafast",
            "--min-seg", "0.2", "--trail-frames", "2",
            "--segment-mode", "grid", "--bpm", "120",
            "--workers", "1",
            "--render-chunk-size", str(chunk_size),
        ])
        assert out_mp4.exists()
        assert out_mp4.stat().st_size > 0

        info = _ffprobe(out_mp4)
        codec_types = {s["codec_type"] for s in info.get("streams", [])}
        assert "video" in codec_types
        assert "audio" in codec_types
        # output should be close to the 4 s source length
        fmt_dur = float(info["format"]["duration"])
        assert 3.0 <= fmt_dur <= 5.5

        # manifest written alongside the output
        manifest = out_mp4.with_suffix(".json")
        assert manifest.exists()
        meta = json.loads(manifest.read_text())
        assert meta["num_segments"] >= 1
        assert len(meta["placements"]) == meta["num_segments"]

    def test_chunked_output_matches_single_pass_duration(self, media, tmp_path):
        audio, clips, videos_dir = media
        common = [
            "--audio", audio, "--videos-dir", videos_dir,
            "--fps", "15", "--width", "160", "--height", "120",
            "--crf", "28", "--preset", "ultrafast", "--min-seg", "0.2",
            "--segment-mode", "grid", "--bpm", "120", "--workers", "1",
            "--trail-frames", "1",
        ]
        durs = []
        for chunk in (0, 1, 5):
            out = tmp_path / f"out_{chunk}.mp4"
            main(common + ["--out", str(out), "--render-chunk-size", str(chunk)])
            durs.append(float(_ffprobe(out)["format"]["duration"]))
        # all chunk configurations produce the same duration
        assert max(durs) - min(durs) < 0.2

    def test_no_audio_input_raises(self, tmp_path, capsys):
        empty = tmp_path / "empty_input"
        empty.mkdir()
        videos = tmp_path / "videos"
        videos.mkdir()
        with pytest.raises(RuntimeError, match="No audio files"):
            main(["--input-dir", str(empty), "--videos-dir", str(videos),
                  "--out-dir", str(tmp_path / "out")])

    def test_batch_mode_exits_nonzero_on_failure(self, tmp_path, click_track, make_clip):
        inp = tmp_path / "input"
        inp.mkdir()
        (inp / "corrupt.wav").write_bytes(b"this is not audio")
        click_track(str(inp / "good.wav"), bpm=120.0, dur=2.0)
        videos = tmp_path / "videos"
        videos.mkdir()
        make_clip(str(videos / "c0.mp4"), dur=1.0, size="160x120", rate=30)
        with pytest.raises(SystemExit) as excinfo:
            main(["--input-dir", str(inp), "--videos-dir", str(videos),
                  "--out-dir", str(tmp_path / "out"), "--workers", "1",
                  "--fps", "15", "--width", "160", "--height", "120",
                  "--crf", "28", "--preset", "ultrafast", "--min-seg", "0.2",
                  "--segment-mode", "grid", "--bpm", "120", "--no-cache"])
        assert excinfo.value.code == 1
