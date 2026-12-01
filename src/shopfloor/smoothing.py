"""Temporal smoothing of per-track state sequences.

Raw frame-by-frame classification flickers: a single WORKING frame inside a
long IDLE run, or a 3-frame UNKNOWN gap while someone is briefly occluded.
This module cleans a per-track sequence of (frame_index, state) so reports and
re-annotation are stable:

  1. **median smoothing** over a small window kills 1-frame salt-and-pepper
  2. **short-segment removal** absorbs runs shorter than ``min_state_frames``
     into their neighbours (bridging), so transient blips disappear
  3. optional **gap bridging** across missing frames of the same track

All operations are label-preserving on long, genuine segments; they only
remove noise below the configured durations. Nothing is invented — bridged
frames are filled from the surrounding, already-observed state.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass
class SmoothingConfig:
    enabled: bool = True
    median_window: int = 5          # odd; frames. 1 disables median step
    min_state_seconds: float = 1.0  # segments shorter than this get absorbed
    bridge_gap_seconds: float = 1.0 # fill same-track gaps up to this long


def _median_filter(states: list[str], window: int) -> list[str]:
    if window <= 1 or len(states) < window:
        return list(states)
    half = window // 2
    out = list(states)
    for i in range(len(states)):
        lo, hi = max(0, i - half), min(len(states), i + half + 1)
        out[i] = Counter(states[lo:hi]).most_common(1)[0][0]
    return out


def _absorb_short_segments(states: list[str], min_frames: int) -> list[str]:
    """Replace runs shorter than min_frames with the previous long state
    (or the next one at the very start)."""
    if min_frames <= 1 or not states:
        return list(states)
    out = list(states)
    n = len(out)
    i = 0
    # find run boundaries
    runs = []
    start = 0
    for j in range(1, n + 1):
        if j == n or out[j] != out[start]:
            runs.append((start, j, out[start]))
            start = j
    for idx, (a, b, val) in enumerate(runs):
        if b - a >= min_frames:
            continue
        # choose a replacement: prefer previous long run, else next
        repl = None
        for k in range(idx - 1, -1, -1):
            if runs[k][1] - runs[k][0] >= min_frames:
                repl = runs[k][2]
                break
        if repl is None:
            for k in range(idx + 1, len(runs)):
                if runs[k][1] - runs[k][0] >= min_frames:
                    repl = runs[k][2]
                    break
        if repl is not None:
            for m in range(a, b):
                out[m] = repl
    return out


def smooth_track(frames: list[int], states: list[str], fps: float,
                 cfg: SmoothingConfig) -> list[str]:
    """Return a smoothed state list aligned to ``frames``/``states``."""
    if not cfg.enabled or not states:
        return list(states)
    w = cfg.median_window if cfg.median_window % 2 == 1 else cfg.median_window + 1
    out = _median_filter(states, w)
    min_frames = max(1, int(round(cfg.min_state_seconds * fps)))
    out = _absorb_short_segments(out, min_frames)
    return out


def ema_boxes(frames: list[int], boxes: list[tuple[float, float, float, float]],
              alpha: float = 0.4) -> list[tuple[float, float, float, float]]:
    """Exponentially smooth a per-frame box sequence so it stops jittering.

    ``alpha`` is the weight of the new observation (0.4 = fairly steady, still
    tracks real movement). Corners are smoothed independently; the sequence is
    assumed already sorted by frame. Contiguity is not required — this only
    smooths the observed frames, gaps are left to the caller.
    """
    out: list[tuple[float, float, float, float]] = []
    prev: tuple[float, float, float, float] | None = None
    for b in boxes:
        if prev is None:
            prev = b
        else:
            prev = tuple(alpha * n + (1 - alpha) * p for n, p in zip(b, prev))
        out.append(prev)
    return out


def median_filter_numeric(values: list[float], window: int) -> list[float]:
    """Median-smooth a numeric series (e.g. per-frame headcount) to tame the
    frame-to-frame jitter of a detector without lagging real changes much.
    Odd window; window<=1 is a no-op."""
    if window <= 1 or len(values) < window:
        return list(values)
    import statistics
    half = window // 2
    out = list(values)
    for i in range(len(values)):
        lo, hi = max(0, i - half), min(len(values), i + half + 1)
        out[i] = statistics.median(values[lo:hi])
    return out


def consolidate_events(rows: list[list], bridge_gap_s: float,
                       min_seconds: float) -> list[list]:
    """Merge fragmented notable events, then drop the ones still too short.

    Events are opened/closed off the raw per-frame state, so a flickering
    signal emits a burst of tiny spans. Within each ``(track_id, kind)`` we
    merge spans whose gap is ``<= bridge_gap_s`` into one, then discard any
    merged span shorter than ``min_seconds``.

    ``rows`` are ``[track_id, kind, start_s, end_s, duration_s]``.
    Returns rows in the same shape, start-sorted.
    Bridging wins over the min-duration cut: many 0.1s blips close together
    become one real span and survive, which is the whole point.
    """
    if not rows:
        return []
    from collections import defaultdict
    by_key: dict[tuple, list[list]] = defaultdict(list)
    for r in rows:
        by_key[(r[0], r[1])].append(list(r))

    out: list[list] = []
    for (tid, kind), group in by_key.items():
        group.sort(key=lambda r: r[2])
        cur = group[0][:]
        for nxt in group[1:]:
            gap = nxt[2] - cur[3]
            if gap <= bridge_gap_s:
                cur[3] = max(cur[3], nxt[3])          # extend end
            else:
                out.append(cur)
                cur = nxt[:]
        out.append(cur)

    merged = []
    for r in out:
        dur = round(r[3] - r[2], 1)
        if dur + 1e-9 < min_seconds:
            continue
        merged.append([r[0], r[1], round(r[2], 1), round(r[3], 1), dur])
    merged.sort(key=lambda r: (r[2], r[0]))
    return merged


def segments_from_states(frames: Sequence[int], states: Sequence[str], fps: float,
                         *, split_gaps: bool = False):
    """Collapse a per-frame state list into contiguous segments.

    Yields dicts: {state, start_frame, end_frame, start_s, end_s, duration_s}.
    """
    if not frames:
        return
    start = 0
    for j in range(1, len(frames) + 1):
        if (j == len(frames) or states[j] != states[start]
                or (split_gaps and frames[j] != frames[j - 1] + 1)):
            sf, ef = frames[start], frames[j - 1]
            yield {
                "state": states[start],
                "start_frame": sf,
                "end_frame": ef,
                "start_s": round(sf / fps, 2),
                "end_s": round((ef + 1) / fps, 2),
                "duration_s": round((ef - sf + 1) / fps, 2),
            }
            start = j
