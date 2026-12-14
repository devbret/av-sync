import math
import random
from typing import List, Dict, Tuple, Optional
from collections import namedtuple

import numpy as np

from .features import (FEATURE_DIMS, _DIM, _interp_curve, build_segment_profiles,
                       profile_vector, feature_weights)

POOL_PENALTY   = 0.20
GAP_PENALTY    = 0.80
PALETTE_WEIGHT = 0.20

def score_windows(
    v: Dict,
    win: int,
    seg_vec: np.ndarray,
    weights: np.ndarray,
    seg_curve: Optional[np.ndarray],
    curve_weight: float,
    align_weight: float,
    means_cache: Dict,
    impact_weight: float = 0.0
) -> Tuple[np.ndarray, np.ndarray, int]:
    feat = v["feat"]
    n    = feat.shape[0]
    win  = int(max(1, min(win, n)))
    key  = (v["path"], win)
    means = means_cache.get(key)
    if means is None:
        cs    = np.vstack([np.zeros((1, feat.shape[1])), np.cumsum(feat, axis=0)])
        means = (cs[win:] - cs[:-win]) / float(win)
        means_cache[key] = means
    n_w  = means.shape[0]
    wsum = float(np.sum(weights))
    if wsum > 0:
        d_feat = np.sum(((means - seg_vec) ** 2) * weights, axis=1) / wsum
    else:
        d_feat = np.zeros(n_w, dtype=float)

    d_curve = np.ones(n_w, dtype=float)
    d_align = np.zeros(n_w, dtype=float)
    if seg_curve is not None and seg_curve.size >= 2 and win > 1:
        motion = np.asarray(v["timeline"]["scores"], dtype=float)[:n]
        W = np.lib.stride_tricks.sliding_window_view(motion, win)
        c = _interp_curve(np.linspace(0.0, 1.0, seg_curve.size), seg_curve, np.linspace(0.0, 1.0, win))
        if win >= 3:
            cz   = c - c.mean()
            cn   = float(np.linalg.norm(cz))
            Wc   = W - W.mean(axis=1, keepdims=True)
            Wn   = np.linalg.norm(Wc, axis=1)
            corr = (Wc @ cz) / (Wn * cn + 1e-9)
            d_curve = 1.0 - np.clip(corr, -1.0, 1.0)
        if align_weight > 0:
            peak    = float(np.argmax(c)) / float(win - 1)
            d_align = (peak - W.argmax(axis=1) / float(win - 1)) ** 2

    d_impact = np.zeros(n_w, dtype=float)
    if impact_weight > 0 and win > 1:
        pace  = feat[:, _DIM["pace"]]
        k     = int(max(1, min(win - 1, round(0.1 / max(1e-6, float(v["step"]))))))
        cs_p  = np.concatenate([[0.0], np.cumsum(pace)])
        front = (cs_p[1 + k : 1 + k + n_w] - cs_p[1 : 1 + n_w]) / float(k)
        d_impact = 0.5 * (1.0 - (front - means[:, _DIM["pace"]]))
    eff_curve = curve_weight * min(1.0, max(0.0, (win - 3) / 13.0))
    cost = (1.0 - eff_curve) * d_feat + eff_curve * d_curve + align_weight * d_align + impact_weight * d_impact
    return cost, means, win

def section_pools(
    videos: List[Dict],
    seg_vecs: List[np.ndarray],
    sections: List[int],
    weights: np.ndarray,
    pool_frac: float
) -> Dict[int, set]:
    n_v  = len(videos)
    size = n_v if pool_frac >= 1.0 else min(n_v, max(3, int(math.ceil(pool_frac * n_v))))
    wsum = float(np.sum(weights))
    pools: Dict[int, set] = {}
    for sec in sorted(set(sections)):
        members = [seg_vecs[i] for i, s in enumerate(sections) if s == sec]
        sec_vec = np.mean(members, axis=0)
        dists   = np.array([np.sum(((v["profile"] - sec_vec) ** 2) * weights) / wsum for v in videos], dtype=float)
        order   = np.argsort(dists, kind="stable")
        pools[sec] = set(int(i) for i in order[:size])
    return pools

Cand = namedtuple("Cand", "vi j win cost bright warm pace vec")

class _Hyp:
    __slots__ = ("cost", "node", "use", "last", "used", "lastc", "sec")

    def __init__(self, cost, node, use, last, used, lastc, sec):
        self.cost  = cost
        self.node  = node
        self.use   = use
        self.last  = last
        self.used  = used
        self.lastc = lastc
        self.sec   = sec

def choose_clips_for_segments(
    segments: List[Dict],
    library: Dict,
    audio_seg_curves: Optional[List[np.ndarray]] = None,
    clip_strategy: str = "timeline",
    no_reuse: float = 1.25,
    jitter: float = 0.15,
    diversity_cooldown: int = 3,
    pairing: str = "smart",
    curve_weight: float = 0.60,
    align_weight: float = 0.25,
    min_source_gap: int = 0,
    clip_topk: int = 4,
    reuse_penalty: float = 0.30,
    beam_width: int = 8,
    visual_weight: float = 1.0,
    pool_frac: float = 0.5,
    impact_weight: float = 0.25
) -> List[Dict]:
    videos = [v for v in library["videos"] if v.get("feat") is not None and v["feat"].shape[0] > 0]
    if not videos:
        raise RuntimeError("No analyzable videos available to choose from.")

    rng = random.Random(1337)
    n_v = len(videos)
    if min_source_gap > 0:
        gap_req = min(min_source_gap, n_v - 1)
    else:
        gap_req = max(diversity_cooldown, (n_v + 1) // 2)
    gap_req = max(0, min(gap_req, n_v - 1))

    curve_weight = float(max(0.0, min(1.0, curve_weight)))
    align_weight = float(max(0.0, align_weight))
    beam_width   = max(1, int(beam_width))
    clip_topk    = max(1, int(clip_topk))
    max_cands    = max(16, 4 * beam_width)

    weights = feature_weights(visual_weight, library["active"], pairing)
    if clip_strategy != "timeline":
        weights = np.zeros_like(weights)
    profiles = build_segment_profiles(segments)
    seg_vecs = [profile_vector(p) for p in profiles]
    sections = [int(s.get("section", 0)) for s in segments]
    pools    = None
    if float(np.sum(weights)) > 0 and pool_frac < 1.0:
        pools = section_pools(videos, seg_vecs, sections, weights, pool_frac)

    bi, wi, pi = _DIM["brightness"], _DIM["warmth"], _DIM["pace"]

    def make_cand(vi: int, j: int, win: int, cost_j: float, pool_pen: float, means: np.ndarray) -> Cand:
        return Cand(vi, j, win, float(cost_j) + pool_pen,
                    float(means[j, bi]), float(means[j, wi]), float(means[j, pi]), means[j].copy())

    means_cache: Dict = {}
    beam = [_Hyp(0.0, None, {}, {}, {}, None, None)]

    for t, seg in enumerate(segments):
        target  = float(seg["duration"])
        sec     = sections[t]
        seg_vec = seg_vecs[t]
        seg_curve = None
        if clip_strategy == "timeline" and audio_seg_curves is not None and t < len(audio_seg_curves):
            seg_curve = audio_seg_curves[t]

        primary: List[Cand]   = []
        secondary: List[Cand] = []
        for vi, v in enumerate(videos):
            win = max(1, int(round(target / v["step"])))
            cost, means, win = score_windows(v, win, seg_vec, weights, seg_curve, curve_weight, align_weight, means_cache,
                                             impact_weight if clip_strategy == "timeline" else 0.0)
            pool_pen = POOL_PENALTY if (pools is not None and vi not in pools[sec]) else 0.0
            if clip_strategy != "timeline":
                j = rng.randint(0, cost.size - 1)
                primary.append(make_cand(vi, j, win, cost[j], pool_pen, means))
                continue
            order = np.argsort(cost, kind="stable")
            taken: List[int] = []
            for j in order[: max(50, 25 * clip_topk)]:
                j = int(j)
                if any(abs(j - q) < win for q in taken):
                    continue
                taken.append(j)
                c = make_cand(vi, j, win, cost[j], pool_pen, means)
                (primary if len(taken) == 1 else secondary).append(c)
                if len(taken) >= clip_topk:
                    break
        secondary.sort(key=lambda c: (c.cost, c.vi, c.j))
        cands = primary + secondary[: max(0, max_cands - len(primary))]

        scored: List[Tuple[float, int, Cand]] = []
        for h_i, h in enumerate(beam):
            prev     = h.lastc
            boundary = prev is not None and sec != h.sec
            for c in cands:
                if prev is not None and c.vi == prev.vi and n_v > 1:
                    continue
                used = h.used.get(c.vi)
                if used:
                    nr = no_reuse / videos[c.vi]["step"]
                    if any(c.j < ue + nr and c.j + c.win > us - nr for us, ue in used):
                        continue
                total = h.cost + c.cost + reuse_penalty * h.use.get(c.vi, 0)
                li = h.last.get(c.vi)
                if li is not None and (t - li) < gap_req:
                    total += GAP_PENALTY * (gap_req - (t - li)) / float(max(1, gap_req))
                if prev is not None and not boundary:
                    total += PALETTE_WEIGHT * 0.5 * (abs(c.bright - prev.bright) + abs(c.warm - prev.warm))
                scored.append((total, h_i, c))
        if not scored:
            for h_i, h in enumerate(beam):
                prev = h.lastc
                pool = [c for c in cands if prev is None or c.vi != prev.vi] or cands
                c = min(pool, key=lambda c: (c.cost, c.vi, c.j))
                scored.append((h.cost + c.cost, h_i, c))
        scored.sort(key=lambda x: (x[0], x[1], x[2].vi, x[2].j))

        new_beam: List[_Hyp] = []
        for total, h_i, c in scored[:beam_width]:
            h    = beam[h_i]
            use  = dict(h.use)
            last = dict(h.last)
            used = {k: list(vv) for k, vv in h.used.items()}
            use[c.vi] = use.get(c.vi, 0) + 1
            last[c.vi] = t
            used.setdefault(c.vi, []).append((c.j, c.j + c.win))
            new_beam.append(_Hyp(total, (c, h.node), use, last, used, c, sec))
        beam = new_beam

    best  = min(beam, key=lambda h: h.cost)
    picks: List[Cand] = []
    node  = best.node
    while node is not None:
        c, node = node
        picks.append(c)
    picks.reverse()

    chosen: List[Dict] = []
    for t, c in enumerate(picks):
        v      = videos[c.vi]
        target = float(segments[t]["duration"])
        start  = c.j * v["step"]
        if jitter > 0:
            start += rng.uniform(-jitter, jitter)
        if v["dur"] > target:
            start = min(start, v["dur"] - target)
        start  = max(0.0, start)
        bucket = "slow" if c.pace < 1.0 / 3.0 else ("medium" if c.pace < 2.0 / 3.0 else "fast")
        chosen.append({
            "path":         v["path"],
            "motion_score": float(v["motion_score"]),
            "bucket":       bucket,
            "start":        float(start),
            "src_dur":      float(v["dur"]),
            "section":      sections[t],
            "match_cost":   float(c.cost),
            "segment_profile": {k: float(profiles[t].get(k, 0.5)) for k in FEATURE_DIMS},
            "window_profile":  {k: float(x) for k, x in zip(FEATURE_DIMS, c.vec)}
        })
    return chosen
