"""Tests for avsync.config: the typed pipeline configuration."""
import argparse

import pytest

from avsync.cli import build_parser
from avsync.config import Config


class TestConfig:
    def test_defaults_match_parser_defaults(self):
        args = build_parser().parse_args([])
        cfg = Config.from_args(args)
        for name in ("segment_mode", "min_seg", "fps", "width", "height",
                     "clip_strategy", "motion_method", "preset", "render_chunk_size"):
            assert getattr(cfg, name) == getattr(args, name)

    def test_from_args_ignores_plumbing(self):
        ns = argparse.Namespace(segment_mode="grid", bpm=140.0, audio="x.wav",
                                input_dir="nope", out=None, out_dir="o", workers=0)
        cfg = Config.from_args(ns)
        assert cfg.segment_mode == "grid"
        assert cfg.bpm == 140.0
        assert not hasattr(cfg, "audio")

    def test_from_args_missing_attrs_fall_back_to_defaults(self):
        cfg = Config.from_args(argparse.Namespace())
        assert cfg.fps == 60
        assert cfg.segment_mode == "beats"

    def test_as_dict_round_trip(self):
        cfg = Config()
        d = cfg.as_dict()
        assert d["fps"] == 60
        assert Config(**d) == cfg

    def test_is_immutable(self):
        import dataclasses

        cfg = Config()
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.fps = 30
