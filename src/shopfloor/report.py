"""Per-person HTML report with an embedded, click-to-seek video.

Self-contained except for the annotated video, which is referenced by a
relative path (``annotated.mp4``) sitting next to ``report.html`` — embedding a
full clip as base64 would bloat the file to hundreds of MB. Everything else
(CSS, SVG charts, base64 track thumbnails) is inlined so the report opens
anywhere.

For each track it shows a snapshot ("who this is"), a state breakdown bar, a
timeline strip (smoothed states across time), advisory active %, and its
notable events. Clicking any timeline segment or event row seeks the embedded
video to that moment.

Everything is advisory and labelled as observed behaviour — never an employee
verdict. Track IDs are temporary visual tracks, not identities; the snapshot is
there precisely because the number alone means nothing.

Note on seeking: the annotated video only spans the *processed* frame range, so
absolute source times are offset by the range start before seeking.
"""

from __future__ import annotations

import base64
import html
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import profile as profile_mod
from . import states
from .smoothing import segments_from_states

# State -> hex (from the BGR annotation colours, kept consistent).
_HEX = {s: "#%02x%02x%02x" % (c[2], c[1], c[0]) for s, c in states.COLORS.items()}
_DEFAULT_HEX = "#c800ff"


#: Colours for the productive/unproductive split — deliberately distinct from
#: the per-state palette so the two readings never get confused.
_CLASS_HEX = {profile_mod.PRODUCTIVE: "#1f9d55",
              profile_mod.UNPRODUCTIVE: "#d64545",
              profile_mod.NEUTRAL: "#9aa1ab"}
_CLASS_TITLE = {profile_mod.PRODUCTIVE: "Productive",
                profile_mod.UNPRODUCTIVE: "Unproductive",
                profile_mod.NEUTRAL: "Neutral"}


def _hex(state: str) -> str:
    return _HEX.get(state, _DEFAULT_HEX)


def _split(counter: Counter, per: float, cmap: dict) -> dict:
    """Reduce a state histogram to the productive/unproductive split.

    Neutral time is reported but excluded from ``pct`` — the score answers
    "of the time we could judge, how much was productive?"."""
    secs = {profile_mod.PRODUCTIVE: 0.0, profile_mod.UNPRODUCTIVE: 0.0,
            profile_mod.NEUTRAL: 0.0}
    for state, n in counter.items():
        secs[cmap.get(state, profile_mod.NEUTRAL)] += n * per
    judged = secs[profile_mod.PRODUCTIVE] + secs[profile_mod.UNPRODUCTIVE]
    secs["judged"] = judged
    secs["pct"] = (100 * secs[profile_mod.PRODUCTIVE] / judged) if judged else None
    return secs


def _donut(secs: dict, size=132, thick=17) -> str:
    """Productive vs unproductive as a donut, with the % in the middle."""
    import math
    total = secs["judged"] + secs[profile_mod.NEUTRAL]
    if total <= 0:
        return ""
    r = (size - thick) / 2.0
    cx = cy = size / 2.0
    circ = 2 * math.pi * r
    parts = [f'<svg class="donut" viewBox="0 0 {size} {size}" width="{size}" '
             f'height="{size}" role="img">']
    off = 0.0
    for key in (profile_mod.PRODUCTIVE, profile_mod.UNPRODUCTIVE, profile_mod.NEUTRAL):
        v = secs[key]
        if v <= 0:
            continue
        seg = circ * v / total
        parts.append(
            f'<circle cx="{cx}" cy="{cy}" r="{r:.2f}" fill="none" '
            f'stroke="{_CLASS_HEX[key]}" stroke-width="{thick}" '
            f'stroke-dasharray="{seg:.2f} {circ - seg:.2f}" '
            f'stroke-dashoffset="{-off:.2f}" '
            f'transform="rotate(-90 {cx} {cy})">'
            f'<title>{_CLASS_TITLE[key]} {_fmt_hms(v)}</title></circle>')
        off += seg
    txt = f'{secs["pct"]:.0f}%' if secs["pct"] is not None else "—"
    parts.append(
        f'<text x="{cx}" y="{cy}" class="dn-v">{txt}</text>'
        f'<text x="{cx}" y="{cy + 15}" class="dn-k">productive</text></svg>')
    return "".join(parts)


def _split_bar(secs: dict, width=760, height=16) -> str:
    """A slim productive|unproductive|neutral bar for per-track cards."""
    total = secs["judged"] + secs[profile_mod.NEUTRAL]
    if total <= 0:
        return ""
    x = 0.0
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
             f'height="{height}" preserveAspectRatio="none" class="bd">']
    for key in (profile_mod.PRODUCTIVE, profile_mod.UNPRODUCTIVE, profile_mod.NEUTRAL):
        v = secs[key]
        if v <= 0:
            continue
        w = v / total * width
        parts.append(
            f'<rect x="{x:.1f}" y="0" width="{max(0.0, w - 1):.1f}" '
            f'height="{height}" fill="{_CLASS_HEX[key]}">'
            f'<title>{_CLASS_TITLE[key]} {_fmt_hms(v)}</title></rect>')
        x += w
    parts.append("</svg>")
    return "".join(parts)


def _scene_hex(state: str) -> str:
    c = states.SCENE_COLORS.get(state)
    return "#%02x%02x%02x" % (c[2], c[1], c[0]) if c else "#888888"


def _thumb_data_uri(crop: np.ndarray, height: int = 160) -> str:
    h, w = crop.shape[:2]
    if h > 0:
        scale = height / h
        crop = cv2.resize(crop, (max(1, int(w * scale)), height))
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _fmt_hms(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


#: Candidate tick spacings in seconds — the axis picks the smallest that keeps
#: labels from crowding (aiming for ~6–10 ticks across the strip).
_TICK_STEPS_S = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600]


def _nice_step(total_s: float, target_ticks: int = 8) -> float:
    """Pick a human-friendly tick interval for a strip spanning ``total_s``."""
    if total_s <= 0:
        return 1.0
    raw = total_s / max(1, target_ticks)
    for s in _TICK_STEPS_S:
        if s >= raw:
            return float(s)
    return float(_TICK_STEPS_S[-1])


def _time_axis_svg(frames, fps, start_dt=None, width=760, height=18) -> str:
    """A shared ruler for the per-track strip stack: tick marks + time labels on
    the *same* ``x = (frame - f0)/span`` axis the strips use, so every segment
    can be read against real time. Labels are wall-clock when a start datetime
    is known, else elapsed ``m:ss`` from the video start.

    Purely visual — not clickable — so it never competes with the strips for
    clicks; it just tells you *when*.
    """
    if not frames:
        return ""
    f0, f1 = frames[0], frames[-1]
    span_f = max(1, f1 - f0)
    t0 = f0 / fps
    t1 = f1 / fps
    total_s = max(1e-6, t1 - t0)
    step = _nice_step(total_s)

    def _label(abs_s: float) -> str:
        # Always label in a *global* clock (wall time if known, else absolute
        # video time) so ticks mean the same instant on every track's strip —
        # elapsed-from-strip-start would make each track's "0:00" a different
        # real moment, defeating the shared scale.
        if start_dt is not None:
            from datetime import timedelta
            return (start_dt + timedelta(seconds=abs_s)).strftime("%H:%M:%S")
        s = int(round(max(0, abs_s)))
        m, sec = divmod(s, 60)
        h, m = divmod(m, 60)
        return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
             f'height="{height}" preserveAspectRatio="none" '
             f'role="img" class="axis" aria-hidden="true">']
    # first tick at the first multiple of step at/after t0
    import math
    first = math.ceil(t0 / step) * step
    tick = first
    while tick <= t1 + 1e-6:
        x = (tick * fps - f0) / span_f * width
        # keep labels off the very edges so they don't clip
        anchor = "middle"
        if x < 1:
            x, anchor = 1, "start"
        elif x > width - 1:
            x, anchor = width - 1, "end"
        parts.append(
            f'<line x1="{x:.1f}" y1="0" x2="{x:.1f}" y2="5" '
            f'class="ax-tk"/>'
            f'<text x="{x:.1f}" y="15" text-anchor="{anchor}" '
            f'class="ax-lb">{_label(tick)}</text>')
        tick += step
    parts.append("</svg>")
    return "".join(parts)


def _headcount_svg(series, offset_s, width=760, height=150) -> str:
    """Headcount over time: raw (thin, faint) + median-smoothed (bold) lines on
    a shared value axis, with the expected-staffing threshold dashed across and
    understaffed stretches shaded. Clicking anywhere seeks the video to that
    moment (an invisible full-height overlay carries per-column data-t).

    ``series`` is the dict from ``Pipeline.scene_headcount_series``.
    """
    frames = series.get("frames") or []
    if len(frames) < 2:
        return ""
    raw = series["raw"]; smooth = series["smooth"]
    fps = series["fps"]; expected = series["expected"]
    f0, f1 = frames[0], frames[-1]
    span_f = max(1, f1 - f0)
    pad_l, pad_r, pad_t, pad_b = 30, 8, 10, 4
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    ymax = max(max(raw), expected, 1)
    ytop = ymax + 1                                   # a little headroom

    def X(fr):
        return pad_l + (fr - f0) / span_f * plot_w

    def Y(v):
        return pad_t + (1 - v / ytop) * plot_h

    def _pts(vals):
        return " ".join(f"{X(fr):.1f},{Y(v):.1f}" for fr, v in zip(frames, vals))

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
             f'height="{height}" preserveAspectRatio="none" class="hc" '
             f'role="img">']

    # understaffed shading: contiguous stretches where smoothed count < expected
    x0 = None
    for i, (fr, v) in enumerate(zip(frames, smooth)):
        under = v < expected
        if under and x0 is None:
            x0 = fr
        if (not under or i == len(frames) - 1) and x0 is not None:
            xa, xb = X(x0), X(fr)
            parts.append(f'<rect x="{xa:.1f}" y="{pad_t}" '
                         f'width="{max(0.5, xb - xa):.1f}" height="{plot_h}" '
                         f'class="hc-under"/>')
            x0 = None

    # horizontal gridlines + y labels at integer counts (thin them if tall)
    stepv = 1 if ytop <= 12 else max(1, round(ytop / 8))
    v = 0
    while v <= ymax:
        y = Y(v)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" '
                     f'y2="{y:.1f}" class="hc-grid"/>'
                     f'<text x="{pad_l - 5}" y="{y + 3:.1f}" '
                     f'class="hc-yl">{v}</text>')
        v += stepv

    # expected-staffing threshold
    yt = Y(expected)
    parts.append(f'<line x1="{pad_l}" y1="{yt:.1f}" x2="{width - pad_r}" '
                 f'y2="{yt:.1f}" class="hc-thr"/>'
                 f'<text x="{width - pad_r}" y="{yt - 3:.1f}" '
                 f'text-anchor="end" class="hc-thrl">expected {expected}</text>')

    # the two lines: raw faint, smoothed bold
    parts.append(f'<polyline points="{_pts(raw)}" class="hc-raw"/>')
    parts.append(f'<polyline points="{_pts(smooth)}" class="hc-smooth"/>')

    # invisible seek overlay: one hair-wide column per sample carrying data-t
    step = max(1, len(frames) // 400)                 # cap the rect count
    for i in range(0, len(frames), step):
        fr = frames[i]
        xa = X(fr)
        xb = X(frames[min(i + step, len(frames) - 1)])
        vt = max(0.0, fr / fps - offset_s)
        lab = _fmt_hms(fr / fps)
        parts.append(f'<rect class="hc-seek" x="{xa:.1f}" y="{pad_t}" '
                     f'width="{max(1.0, xb - xa):.1f}" height="{plot_h}" '
                     f'fill="transparent" data-t="{vt:.2f}">'
                     f'<title>{lab} — raw {raw[i]}, smoothed '
                     f'{smooth[i]:.0f} — click to seek</title></rect>')
    parts.append("</svg>")
    return "".join(parts)


def _timeline_svg(frames, sm_states, fps, offset_s, hexfn=_hex,
                  width=760, height=34, relabel=None, titlefn=None) -> str:
    """A horizontal strip coloured over time, on the video's frame axis. Each
    segment is a button that seeks the video to its (video-relative) start.

    All three per-track strips share this same ``x = (frame - f0)/span`` axis so
    a vertical column means the *same instant* in every strip — the split, the
    state and the timeline line up as one scale.

    ``relabel(state) -> label`` optionally maps each frame to a coarser label
    (e.g. state -> productive/unproductive) *before* segmenting, so contiguous
    same-label frames merge into chronological blocks that still align in time.
    ``hexfn`` / ``titlefn`` then colour and describe those labels.
    """
    if not frames:
        return ""
    seq = [relabel(s) for s in sm_states] if relabel else sm_states
    f0, f1 = frames[0], frames[-1]
    span = max(1, f1 - f0)
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
             f'height="{height}" preserveAspectRatio="none" '
             f'role="img" class="tl">']
    for seg in segments_from_states(frames, seq, fps, split_gaps=True):
        x = (seg["start_frame"] - f0) / span * width
        w = max(0.5, (seg["end_frame"] - seg["start_frame"] + 1) / span * width)
        vt = max(0.0, seg["start_s"] - offset_s)
        if titlefn:
            title = titlefn(seg)
        else:
            title = (f'{html.escape(seg["state"])} — click to seek to '
                     f'{seg["start_s"]:.0f}s')
        parts.append(
            f'<rect class="seg" x="{x:.1f}" y="0" width="{w:.1f}" '
            f'height="{height}" fill="{hexfn(seg["state"])}" data-t="{vt:.2f}">'
            f'<title>{title}</title></rect>')
    parts.append("</svg>")
    return "".join(parts)


def _events_strip(ev, offset_s, frames, fps, cmap,
                  width=760, height=34) -> str:
    """Notable events as spans on the *same* frame axis as the state strips, so
    they line up as the third row of the scale. Each span seeks to its start;
    colour follows the event's productive/unproductive class."""
    if frames is None or not len(frames):
        return ""
    f0, f1 = frames[0], frames[-1]
    span = max(1, f1 - f0)
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
             f'height="{height}" preserveAspectRatio="none" '
             f'role="img" class="tl evstrip">']
    if ev is None or not len(ev):
        parts.append("</svg>")
        return "".join(parts)
    for _, r in ev.sort_values("start_s").iterrows():
        sf = float(r["start_s"]) * fps
        ef = float(r["end_s"]) * fps
        x = (sf - f0) / span * width
        w = max(2.0, (ef - sf) / span * width)
        vt = max(0.0, float(r["start_s"]) - offset_s)
        cls = cmap.get(str(r["event"]), profile_mod.NEUTRAL)
        col = _CLASS_HEX.get(cls, _CLASS_HEX[profile_mod.NEUTRAL])
        parts.append(
            f'<rect class="seg" x="{x:.1f}" y="4" width="{w:.1f}" '
            f'height="{height - 8}" rx="3" fill="{col}" data-t="{vt:.2f}">'
            f'<title>{html.escape(str(r["event"]))} — {r["start_s"]:.0f}s '
            f'({r["duration_s"]:.1f}s) — click to seek</title></rect>')
    parts.append("</svg>")
    return "".join(parts)


def _ordered_states(counter: Counter) -> list[str]:
    """Known states in their canonical order, then any extra labels (pose rules
    emit labels outside ALL_STATES) so nothing observed is silently dropped."""
    extra = sorted(s for s in counter if s not in states.ALL_STATES)
    return [s for s in states.ALL_STATES if s in counter] + extra


def _breakdown_svg(counter: Counter, per: float, width=760, height=26) -> str:
    """A single stacked bar of time-in-state."""
    total = sum(counter.values())
    if total == 0:
        return ""
    x = 0.0
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
             f'height="{height}" preserveAspectRatio="none" class="bd">']
    for s in _ordered_states(counter):
        n = counter.get(s, 0)
        if n == 0:
            continue
        w = n / total * width
        parts.append(
            f'<rect x="{x:.1f}" y="0" width="{max(0.0, w-1):.1f}" '
            f'height="{height}" fill="{_hex(s)}"><title>{s} '
            f'{n * per:.1f}s</title></rect>')
        x += w
    parts.append("</svg>")
    return "".join(parts)


def _legend(labels_colors) -> str:
    items = []
    for lab, col in labels_colors:
        items.append(
            f'<span class="lg"><i style="background:{col}"></i>'
            f'{html.escape(lab)}</span>')
    return '<div class="legend">' + "".join(items) + "</div>"


def _scene_section(pipe, profile, offset_s, start_dt=None) -> str:
    """Whole-floor staffing panel: summary KPIs + a clickable timeline strip."""
    if not getattr(profile, "scene", None) or not profile.scene.enabled:
        return ""
    summ = pipe.scene_summary()
    frames, sm = pipe._scene_smoothed()
    if not summ or not frames:
        return ""
    fps = profile.fps
    strip = _timeline_svg(frames, sm, fps, offset_s, hexfn=_scene_hex)
    pct = summ.get("understaffed_pct")
    pct_txt = f"{pct:.0f}%" if pct is not None else "—"
    # jump-to buttons for each understaffed span
    spans = [s for s in segments_from_states(frames, sm, fps)
             if s["state"] == states.SCENE_UNDERSTAFFED]
    chips = "".join(
        f'<button class="chip" data-t="{max(0.0, s["start_s"]-offset_s):.2f}">'
        f'{_fmt_hms(s["start_s"])} · {s["duration_s"]:.0f}s</button>'
        for s in spans[:40])
    chips_block = (f'<div class="lbl">Understaffed spans — click to jump</div>'
                   f'<div class="chips">{chips}</div>') if chips else ""

    # headcount line chart (raw vs smoothed) — only if the pipe exposes the
    # series (older rebuild stand-ins may not).
    hc_block = ""
    series = (pipe.scene_headcount_series()
              if hasattr(pipe, "scene_headcount_series") else None)
    if series:
        hc_block = (
            '<div class="lbl">Headcount over time — raw vs smoothed, '
            'click to seek</div>'
            + _headcount_svg(series, offset_s)
            + _time_axis_svg(series["frames"], series["fps"], start_dt)
            + '<div class="legend">'
              '<span class="lg"><i class="hc-key raw"></i>raw</span>'
              '<span class="lg"><i class="hc-key smooth"></i>smoothed</span>'
              '<span class="lg"><i class="hc-key thr"></i>expected staffing</span>'
              '<span class="lg"><i class="hc-key under"></i>understaffed</span>'
              '</div>')
    return f"""
    <section class="card scene" id="scene">
      <div class="hd"><div class="meta">
        <div class="tag">WHOLE-FLOOR</div>
        <h2>Staffing</h2>
        <div class="kpi"><b>{pct_txt}</b><span>of time understaffed
          (fewer than {summ['expected_people']} people)</span></div>
        <div class="sub">staffed {_fmt_hms(summ['staffed_s'])} &middot;
          understaffed {_fmt_hms(summ['understaffed_s'])} &middot;
          {summ['understaffed_segments']} understaffed span(s)</div>
      </div></div>
      {hc_block}
      <div class="lbl">Staffing timeline (smoothed) — click to seek</div>
      {strip}
      {_time_axis_svg(frames, fps, start_dt)}
      {_legend([("STAFFED", _scene_hex(states.SCENE_STAFFED)),
                ("UNDERSTAFFED", _scene_hex(states.SCENE_UNDERSTAFFED))])}
      {chips_block}
    </section>"""


def build_report(pipe, profile, out_path: Path, events_df: pd.DataFrame,
                 video_name: str | None = None,
                 stabilized_name: str | None = None,
                 ppe_timeline: pd.DataFrame | None = None) -> Path:
    """Render the HTML report. ``pipe`` is a finished :class:`Pipeline`.

    ``video_name`` is the relative filename of the annotated (live) video
    written next to the report; when given, the report embeds it and every
    timeline segment / event becomes a click-to-seek control.

    ``stabilized_name`` is the smoothed second-pass clip. When present it is the
    default source (steady boxes, no flicker); the raw clip stays available via
    a toggle so both are one click apart.
    """
    fps = profile.fps
    per = 1.0 / fps
    smoothed = pipe.smoothed_track_states()

    # The annotated video starts at the processing range's first frame, so
    # absolute source times must be shifted back by this offset to seek it.
    offset_s = max(0, profile.process_range.start_frame) / fps

    # order tracks by advisory active time (most-present first)
    order = sorted(smoothed.keys(), key=lambda t: -len(smoothed[t][1]))

    # Friendly display numbers: raw reconciled ids are sparse and jump around
    # (Track 4, Track 66…). Show clean sequential "Person 1..N" in presence
    # order, while keeping the real id in data-attributes for seeking/filtering.
    # #1 is the most-present person.
    display_no = {tid: i + 1 for i, tid in enumerate(order)}
    def _name(tid) -> str:
        return f"Person {display_no[tid]}" if tid in display_no else "Track"

    from .ppe_report import STYLES as PPE_STYLES, safety_dashboard
    safety = safety_dashboard(ppe_timeline, events_df, offset_s, _name)
    safety_link = '<a href="#safety">Safety dashboard</a>' if safety else ""

    start_dt = None
    try:
        from .timecode import parse_start_datetime
        start_dt = parse_start_datetime(profile.video_path)
    except Exception:
        pass

    # Label -> productive/unproductive/neutral, as set in the Priority tab.
    cmap = dict(getattr(profile, "classification", None)
                or profile_mod.default_classification())
    floor_counter: Counter = Counter()

    cards = []
    for tid in order:
        frames, sm = smoothed[tid]
        if not frames:
            continue
        counter = Counter(sm)
        secs = _split(counter, per, cmap)
        active_pct = secs["pct"] if secs["pct"] is not None else 0.0
        floor_counter.update(counter)
        present_s = len(frames) * per
        first_s, last_s = frames[0] * per, (frames[-1] + 1) * per

        snap = pipe.snapshots.get(tid)
        thumb = _thumb_data_uri(snap[1]) if snap else ""

        # top states table
        rows = "".join(
            f'<tr><td><i style="background:{_hex(s)}"></i>{html.escape(s)}</td>'
            f'<td>{counter.get(s,0)*per:.1f}s</td></tr>'
            for s in _ordered_states(counter) if counter.get(s, 0))

        # events for this track (clickable rows seek the video)
        ev = events_df[events_df["track_id"] == tid] if len(events_df) else events_df
        ev_rows = ""
        if len(ev):
            for _, r in ev.sort_values("start_s").head(30).iterrows():
                vt = max(0.0, float(r["start_s"]) - offset_s)
                lab = str(r["event"])
                ev_rows += (f'<tr class="seekrow evrow" data-t="{vt:.2f}" '
                            f'data-label="{html.escape(lab)}" '
                            f'data-class="{cmap.get(lab, profile_mod.NEUTRAL)}" '
                            f'data-dur="{float(r["duration_s"]):.2f}">'
                            f'<td>{html.escape(lab)}</td>'
                            f'<td>{r["start_s"]:.0f}–{r["end_s"]:.0f}s</td>'
                            f'<td>{r["duration_s"]:.1f}s</td></tr>')
        else:
            ev_rows = '<tr><td colspan="3" class="muted">none</td></tr>'

        wall = ""
        if start_dt is not None:
            from datetime import timedelta
            a = (start_dt + timedelta(seconds=first_s)).strftime("%H:%M:%S")
            b = (start_dt + timedelta(seconds=last_s)).strftime("%H:%M:%S")
            wall = f'<span class="muted">wall {a}–{b}</span>'

        seek_first = max(0.0, first_s - offset_s)
        dominant = (profile_mod.PRODUCTIVE
                    if secs[profile_mod.PRODUCTIVE] >= secs[profile_mod.UNPRODUCTIVE]
                    else profile_mod.UNPRODUCTIVE)
        cards.append(f"""
        <section class="card trackcard" data-track="{tid}"
                 data-class="{dominant}" data-pct="{active_pct:.1f}">
          <div class="hd">
            <div class="thumb">{f'<img src="{thumb}" alt="{_name(tid)}">' if thumb else '<div class="noimg">no snapshot</div>'}</div>
            <div class="meta">
              <h2>{_name(tid)} <span class="tid">#{tid}</span></h2>
              <div class="kpi"><b style="color:{_CLASS_HEX[dominant]}">
                {active_pct:.0f}%</b><span>productive (advisory)</span></div>
              <div class="sub">present {_fmt_hms(present_s)} &middot;
                seen {first_s:.0f}s–{last_s:.0f}s {wall}</div>
              <button class="chip" data-t="{seek_first:.2f}">▶ jump to first sighting</button>
            </div>
          </div>
          <div class="lbl">Productive vs unproductive — over time, click to seek</div>
          {_timeline_svg(frames, sm, fps, offset_s,
                         hexfn=lambda c: _CLASS_HEX.get(c, _CLASS_HEX[profile_mod.NEUTRAL]),
                         relabel=lambda s: cmap.get(s, profile_mod.NEUTRAL),
                         titlefn=lambda seg: (f'{_CLASS_TITLE.get(seg["state"], seg["state"])}'
                                              f' — click to seek to {seg["start_s"]:.0f}s'))}
          <div class="split-nums">
            <span><i style="background:{_CLASS_HEX[profile_mod.PRODUCTIVE]}"></i>
              productive {_fmt_hms(secs[profile_mod.PRODUCTIVE])}</span>
            <span><i style="background:{_CLASS_HEX[profile_mod.UNPRODUCTIVE]}"></i>
              unproductive {_fmt_hms(secs[profile_mod.UNPRODUCTIVE])}</span>
            <span><i style="background:{_CLASS_HEX[profile_mod.NEUTRAL]}"></i>
              neutral {_fmt_hms(secs[profile_mod.NEUTRAL])}</span>
          </div>
          <div class="lbl">Time in state — same scale, click to seek</div>
          {_timeline_svg(frames, sm, fps, offset_s)}
          <div class="lbl">Notable events — same scale, click to seek</div>
          {_events_strip(ev, offset_s, frames, fps, cmap)}
          {_time_axis_svg(frames, fps, start_dt)}
          <div class="cols">
            <div><div class="lbl">Breakdown — click a header to sort</div>
              <table class="st sortable"><thead><tr>
                <th data-sort="text">state</th><th data-sort="num">time</th>
              </tr></thead><tbody>{rows}</tbody></table></div>
            <div><div class="lbl">Notable events — click a row to seek</div>
              <table class="ev sortable"><thead><tr>
                <th data-sort="text">event</th><th data-sort="text">when</th>
                <th data-sort="num">dur</th></tr></thead>
                <tbody>{ev_rows}</tbody></table></div>
          </div>
        </section>""")

    n_tracks = len(order)
    vid_name = html.escape(Path(profile.video_path).name)

    # ---- top KPI strip (dashboard feel) ----
    total_present_s = sum(len(smoothed[t][1]) for t in order) * per
    all_frames = [f for t in order for f in smoothed[t][0]]
    total_span_s = ((max(all_frames) - min(all_frames)) * per) if all_frames else 0.0
    floor = _split(floor_counter, per, cmap)
    floor_pct = f"{floor['pct']:.0f}%" if floor["pct"] is not None else "—"
    kpis = [("Productive", floor_pct, "of judged person-time"),
            ("Unproductive", _fmt_hms(floor[profile_mod.UNPRODUCTIVE]),
             "flagged for review"),
            ("Tracks", str(n_tracks), "distinct visual tracks"),
            ("Observed", _fmt_hms(total_present_s), "total person-time")]
    if getattr(profile, "scene", None) and profile.scene.enabled:
        ss = pipe.scene_summary()
        if ss and ss.get("understaffed_pct") is not None:
            kpis.append(("Understaffed", f"{ss['understaffed_pct']:.0f}%",
                         f"below {ss['expected_people']} people"))
    kpi_html = "".join(
        f'<div class="stat"><div class="stat-v">{html.escape(v)}</div>'
        f'<div class="stat-k">{html.escape(k)}</div>'
        f'<div class="stat-s">{html.escape(s)}</div></div>'
        for k, v, s in kpis)
    kpi_strip = f'<div class="stats">{kpi_html}</div>'

    # ---- floor-wide overview: the binary split, plus the full label detail ----
    label_rows = "".join(
        f'<tr><td><i style="background:{_hex(s)}"></i>{html.escape(s)}</td>'
        f'<td><span class="pill {cmap.get(s, profile_mod.NEUTRAL)}">'
        f'{_CLASS_TITLE[cmap.get(s, profile_mod.NEUTRAL)]}</span></td>'
        f'<td>{_fmt_hms(n * per)}</td></tr>'
        for s, n in sorted(floor_counter.items(), key=lambda kv: -kv[1]) if n)
    overview = f"""
    <section class="card" id="overview">
      <h2>Whole-floor summary</h2>
      <div class="ov">
        <div class="ov-donut">
          {_donut(floor)}
          {_legend([(_CLASS_TITLE[k], _CLASS_HEX[k]) for k in
                    (profile_mod.PRODUCTIVE, profile_mod.UNPRODUCTIVE,
                     profile_mod.NEUTRAL)])}
        </div>
        <div class="ov-tbl">
          <div class="lbl">Every label, and how it counts</div>
          <table class="st"><thead><tr><th>label</th><th>counts as</th>
            <th>time</th></tr></thead><tbody>{label_rows}</tbody></table>
        </div>
      </div>
      <div class="lbl">All states by time</div>
      {_breakdown_svg(floor_counter, per)}
    </section>"""

    # ---- "by time" view: what everyone was doing at each moment ----------
    # The per-track cards answer "what did this person do?"; this answers
    # "at time T, who was productive and doing what?".
    bucket_s = max(5.0, round(total_span_s / 60.0)) if total_span_s else 5.0
    buckets: dict[int, Counter] = {}
    who: dict[int, dict[str, list[tuple[int, str]]]] = {}
    for tid in order:
        frames, sm = smoothed[tid]
        for f, st in zip(frames, sm):
            b = int((f * per) // bucket_s)
            buckets.setdefault(b, Counter())[st] += 1
            cls = cmap.get(st, profile_mod.NEUTRAL)
            who.setdefault(b, {}).setdefault(cls, []).append((tid, st))

    # Small square avatars per track, built once, so the by-time view can show
    # *who* each chip is (a track number alone means nothing — same reason the
    # per-person cards carry a snapshot).
    avatars: dict[int, str] = {}
    for tid in order:
        snap = pipe.snapshots.get(tid)
        if snap:
            avatars[tid] = _thumb_data_uri(snap[1], height=40)

    time_rows = ""
    for b in sorted(buckets):
        c = buckets[b]
        s = _split(c, per, cmap)
        t0 = b * bucket_s
        vt = max(0.0, t0 - offset_s)
        pct = f"{s['pct']:.0f}%" if s["pct"] is not None else "—"
        names = who.get(b, {})

        def _chips(cls):
            seen, outp = set(), []
            for tid, st in names.get(cls, []):
                if tid in seen:
                    continue
                seen.add(tid)
                av = avatars.get(tid)
                img = (f'<img class="who-av" src="{av}" alt="">' if av
                       else '<i class="who-av noav"></i>')
                outp.append(
                    f'<span class="who {cls}">{img}'
                    f'<span class="who-tx">{_name(tid)} · {html.escape(st)}</span></span>')
            return "".join(outp) or '<span class="muted">—</span>'

        time_rows += (
            f'<tr class="seekrow" data-t="{vt:.2f}" data-pct="{s["pct"] or 0:.1f}">'
            f'<td>{_fmt_hms(t0)}</td>'
            f'<td class="num">{pct}</td>'
            f'<td>{_split_bar(s, width=180, height=12)}</td>'
            f'<td>{_chips(profile_mod.PRODUCTIVE)}</td>'
            f'<td>{_chips(profile_mod.UNPRODUCTIVE)}</td></tr>')

    time_view = f"""
    <section class="card" id="bytime" hidden>
      <h2>By moment in time</h2>
      <div class="sub">Each row is a {bucket_s:.0f}s slice — who was productive,
        who wasn't, and what they were doing. Click a row to seek there.</div>
      <table class="ev sortable"><thead><tr>
        <th data-sort="text">time</th><th data-sort="num">productive</th>
        <th>split</th><th>doing productive work</th>
        <th>flagged for review</th></tr></thead>
      <tbody>{time_rows}</tbody></table>
    </section>"""

    view_tabs = """
    <div class="views">
      <button class="vbtn on" data-view="people">By person</button>
      <button class="vbtn" data-view="time">By time</button>
    </div>"""

    # ---- filter bar (client-side; keeps the report self-contained) ----
    label_opts = "".join(
        f'<option value="{html.escape(s)}">{html.escape(s)}</option>'
        for s, n in sorted(floor_counter.items(), key=lambda kv: -kv[1]) if n)
    track_opts = "".join(f'<option value="{t}">{_name(t)} (#{t})</option>'
                         for t in order)
    filter_bar = f"""
    <section class="card filters" id="filters">
      <div class="lbl">Filter</div>
      <div class="frow">
        <label>Counts as
          <select id="f-class">
            <option value="">any</option>
            <option value="{profile_mod.PRODUCTIVE}">Productive</option>
            <option value="{profile_mod.UNPRODUCTIVE}">Unproductive</option>
            <option value="{profile_mod.NEUTRAL}">Neutral</option>
          </select></label>
        <label>Label
          <select id="f-label"><option value="">any</option>{label_opts}</select>
        </label>
        <label>Track
          <select id="f-track"><option value="">all</option>{track_opts}</select>
        </label>
        <label>Min duration
          <input id="f-dur" type="number" min="0" step="1" value="0"> s</label>
        <button class="chip" id="f-reset">Reset</button>
      </div>
      <div class="fhint" id="f-count"></div>
    </section>"""

    # player block — prefer the stabilized clip, fall back to the raw annotated
    # one. When both exist, a small toggle switches source in place.
    default_src = stabilized_name or video_name
    if default_src:
        toggle = ""
        if stabilized_name and video_name:
            toggle = f"""
        <div class="srcpick">
          <button class="srcbtn on" data-src="{html.escape(stabilized_name)}">Stabilized</button>
          <button class="srcbtn" data-src="{html.escape(video_name)}">Raw</button>
        </div>"""
        player = f"""
      <div class="player" id="player">
        <video id="vid" src="{html.escape(default_src)}" controls preload="metadata"></video>
        {toggle}
        <div class="playhint" id="playhint">Click any timeline segment, event,
          or “jump” button below to seek here.</div>
      </div>"""
        player_note = ""
    else:
        player = ""
        player_note = ('<p class="note">Run with video output enabled to get an '
                       'embedded, click-to-seek clip here.</p>')

    # Legend covers every label actually observed, including pose-rule labels
    # that live outside states.ALL_STATES.
    legend = _legend([(s, _hex(s)) for s in _ordered_states(floor_counter)])

    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Activity report — {vid_name}</title>
<style>
/* Serious light report: pure white field, restrained ink, hairline borders.
   No drop shadows, no loud accent — structure comes from the grid, generous
   whitespace and 1px lines. The accent is a muted slate used sparingly. */
:root{{--bg:#ffffff;--surface:#ffffff;--surface2:#f7f8f9;--ink:#1a1d21;
  --muted:#6b7280;--line:#e5e7eb;--accent:#1f2937;--accent-ink:#ffffff;
  --ok:#1f9d55;--bad:#d64545;--radius:8px;}}
*{{box-sizing:border-box}}
html{{scroll-behavior:smooth}}
body{{margin:0;background:var(--bg);color:var(--ink);
  font:14px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
  padding:0 20px 64px}}
.wrap{{max-width:1180px;margin:0 auto}}
header.top{{position:sticky;top:0;z-index:20;background:var(--bg);
  padding:18px 0 12px;margin:0 auto;border-bottom:1px solid var(--line)}}
h1{{font-size:17px;margin:0;letter-spacing:.01em;font-weight:600}}
.subline{{color:var(--muted);font-size:12px;margin-top:2px}}
.player{{margin:12px auto 16px;background:var(--surface);
  border:1px solid var(--line);border-radius:var(--radius);padding:10px}}
.player video{{width:100%;max-height:52vh;border-radius:9px;display:block;
  background:#000}}
.playhint{{color:var(--muted);font-size:12px;padding:8px 4px 2px}}
.playhint.flash{{color:var(--accent);font-weight:600}}
.srcpick{{display:flex;gap:6px;margin-top:8px}}
.srcbtn{{font:inherit;font-size:12px;cursor:pointer;padding:4px 12px;
  border:1px solid var(--line);background:var(--surface);color:var(--muted);
  border-radius:6px}}
.srcbtn.on{{background:var(--accent);border-color:var(--accent);
  color:var(--accent-ink);font-weight:600}}
.note{{color:var(--muted);font-size:12px;margin:10px auto;padding:10px 12px;
  background:var(--surface);border:1px solid var(--line);
  border-radius:var(--radius)}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));
  gap:10px;margin:14px 0}}
.stat{{background:var(--surface);border:1px solid var(--line);
  border-radius:var(--radius);padding:13px 15px}}
.stat-v{{font-size:25px;font-weight:600;letter-spacing:-.02em;line-height:1.15}}
.stat-k{{font-size:10.5px;font-weight:600;margin-top:4px;
  text-transform:uppercase;letter-spacing:.07em;color:var(--muted)}}
.stat-s{{font-size:11.5px;color:var(--muted);margin-top:2px}}
.legend{{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0;font-size:12px}}
.legend .lg{{display:inline-flex;align-items:center;gap:5px;color:var(--muted)}}
.legend i,.st i{{width:11px;height:11px;border-radius:3px;display:inline-block}}
.card{{margin:0 auto 14px;background:var(--surface);border:1px solid var(--line);
  border-radius:var(--radius);padding:18px 20px}}
.card h2{{font-size:14px;font-weight:600;letter-spacing:.01em}}
.hd{{display:flex;gap:16px;align-items:center;margin-bottom:2px}}
.tag{{display:inline-block;font-size:9.5px;font-weight:700;letter-spacing:.09em;
  color:var(--accent);border:1px solid var(--accent);
  padding:2px 7px;border-radius:4px;margin-bottom:6px}}
.thumb img{{height:110px;border-radius:8px;display:block}}
.thumb .noimg{{height:110px;width:78px;display:flex;align-items:center;
  justify-content:center;background:var(--surface2);color:var(--muted);
  border-radius:8px;font-size:11px;text-align:center}}
.meta h2{{margin:0;font-size:15px;font-weight:600}}
.meta h2 .tid{{font-size:11px;font-weight:500;color:var(--muted);
  margin-left:5px;font-variant-numeric:tabular-nums}}
.kpi{{display:flex;align-items:baseline;gap:7px;margin:3px 0}}
.kpi b{{font-size:26px;letter-spacing:-.02em;font-weight:600}}
.kpi span{{color:var(--muted);font-size:12px}}
.sub{{color:var(--muted);font-size:12px;margin-bottom:8px}}
.muted{{color:var(--muted)}}
.lbl{{font-size:11px;text-transform:uppercase;letter-spacing:.05em;
  color:var(--muted);margin:14px 0 5px;font-weight:600}}
svg.tl,svg.bd{{border-radius:5px;display:block;background:var(--surface2);
  border:1px solid var(--line)}}
svg.tl .seg{{cursor:pointer;transition:opacity .12s}}
svg.tl:hover .seg{{opacity:.55}}
svg.tl .seg:hover{{opacity:1;stroke:var(--ink);stroke-width:1.5}}
/* The three per-track strips share one frame axis; keep them flush so a
   vertical column reads as the same instant across split / state / events. */
.trackcard svg.tl{{margin-bottom:2px}}
svg.tl.evstrip{{background:var(--surface2)}}
/* shared time ruler under the strip stack: ticks + labels, read against the
   same axis. Not interactive — purely a scale. */
svg.axis{{display:block;margin:1px 0 4px;overflow:visible}}
svg.axis .ax-tk{{stroke:var(--muted);stroke-width:1}}
svg.axis .ax-lb{{font:500 9.5px system-ui,sans-serif;fill:var(--muted)}}
/* headcount line chart */
svg.hc{{display:block;background:var(--surface2);border:1px solid var(--line);
  border-radius:5px;overflow:visible}}
svg.hc .hc-grid{{stroke:var(--line);stroke-width:1}}
svg.hc .hc-yl{{font:500 9px system-ui,sans-serif;fill:var(--muted);
  text-anchor:end}}
svg.hc .hc-under{{fill:#d64545;opacity:.09}}
svg.hc .hc-thr{{stroke:#d64545;stroke-width:1.3;stroke-dasharray:5 4;opacity:.8}}
svg.hc .hc-thrl{{font:600 9px system-ui,sans-serif;fill:#b5302f}}
svg.hc .hc-raw{{fill:none;stroke:#9aa1ab;stroke-width:1;opacity:.7;
  vector-effect:non-scaling-stroke}}
svg.hc .hc-smooth{{fill:none;stroke:#1f2937;stroke-width:2;
  stroke-linejoin:round;vector-effect:non-scaling-stroke}}
svg.hc .hc-seek{{cursor:pointer}}
svg.hc .hc-seek:hover{{fill:rgba(31,41,55,.06)!important}}
.hc-key{{width:16px;height:0;border-top-width:3px;border-top-style:solid;
  display:inline-block;vertical-align:middle}}
.hc-key.raw{{border-top-color:#9aa1ab}}
.hc-key.smooth{{border-top-color:#1f2937}}
.hc-key.thr{{border-top-style:dashed;border-top-color:#d64545}}
.hc-key.under{{height:11px;border:0;border-radius:3px;
  background:rgba(214,69,69,.18)}}
.chips{{display:flex;flex-wrap:wrap;gap:7px;margin-top:4px}}
.chip{{font:inherit;font-size:12px;cursor:pointer;border:1px solid var(--line);
  background:var(--surface2);color:var(--ink);padding:4px 10px;border-radius:999px;
  transition:background .12s,border-color .12s}}
.chip:hover{{background:var(--accent);color:var(--accent-ink);
  border-color:var(--accent)}}
.cols{{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:8px}}
@media(max-width:640px){{.cols{{grid-template-columns:1fr}}
  .player{{top:76px}} header.top{{padding-top:14px}}}}
table{{width:100%;border-collapse:collapse;font-size:12.5px}}
th,td{{text-align:left;padding:4px 6px;border-bottom:1px solid var(--line)}}
th{{color:var(--muted);font-weight:600}}
.st td:last-child,.ev td:last-child{{text-align:right;color:var(--muted)}}
.ov{{display:grid;grid-template-columns:auto 1fr;gap:22px;align-items:start;
  margin-top:6px}}
.ov-donut{{display:flex;flex-direction:column;align-items:center;gap:2px}}
svg.donut .dn-v{{font:700 26px system-ui,sans-serif;fill:var(--ink);
  text-anchor:middle;dominant-baseline:middle}}
svg.donut .dn-k{{font:500 10.5px system-ui,sans-serif;fill:var(--muted);
  text-anchor:middle;dominant-baseline:middle}}
.split-nums{{display:flex;flex-wrap:wrap;gap:14px;margin-top:6px;font-size:12px;
  color:var(--muted)}}
.split-nums i{{width:11px;height:11px;border-radius:3px;display:inline-block;
  margin-right:5px;vertical-align:-1px}}
.pill{{font-size:11px;font-weight:600;padding:1px 8px;border-radius:999px;
  color:#fff;white-space:nowrap}}
.pill.productive{{background:#1f9d55}}
.pill.unproductive{{background:#d64545}}
.pill.neutral{{background:#9aa1ab}}
.filters .frow{{display:flex;flex-wrap:wrap;gap:14px;align-items:center;
  font-size:12.5px;color:var(--muted)}}
.filters select,.filters input{{font:inherit;font-size:12.5px;margin-left:6px;
  padding:4px 7px;border:1px solid var(--line);border-radius:8px;
  background:var(--surface2);color:var(--ink)}}
.filters input{{width:74px}}
.fhint{{font-size:12px;color:var(--muted);margin-top:8px}}
.views{{display:flex;gap:6px;margin:14px 0 10px}}
.vbtn{{font:inherit;font-size:12.5px;cursor:pointer;padding:6px 14px;
  border:1px solid var(--line);background:var(--surface);color:var(--muted);
  border-radius:7px}}
.vbtn.on{{background:var(--accent);border-color:var(--accent);
  color:var(--accent-ink);font-weight:600}}
.who{{display:inline-flex;align-items:center;gap:5px;font-size:11px;
  padding:2px 7px 2px 3px;margin:2px 4px 2px 0;border-radius:999px;
  white-space:nowrap;border:1px solid var(--line);background:var(--surface2)}}
.who .who-av{{width:20px;height:20px;border-radius:50%;object-fit:cover;
  display:block;flex:none}}
.who .who-av.noav{{background:var(--line)}}
.who.productive{{border-color:#1f9d55;color:#157a41;background:#f0faf4}}
.who.unproductive{{border-color:#d64545;color:#b5302f;background:#fdf1f1}}
td.num{{text-align:right;font-variant-numeric:tabular-nums}}
table.sortable th[data-sort]:hover{{color:var(--ink)}}
@media(max-width:640px){{.ov{{grid-template-columns:1fr}}}}
tr.seekrow{{cursor:pointer}}
tr.seekrow:hover td{{background:color-mix(in srgb,var(--accent) 12%,transparent)}}
{PPE_STYLES if safety else ""}
</style></head><body>
<div class="wrap">
  <header class="top">
    <h1>Shop-floor activity report</h1>
    <div class="subline">{vid_name} &middot; {n_tracks} tracks &middot;
      fps {fps:.1f}</div>
    {safety_link}
  </header>
  {player}
  {safety}
  {kpi_strip}
  {legend}
  {player_note}
  <p class="note"><b>Observed behaviour only — advisory, not a productivity or
  employee verdict.</b> Track IDs are temporary visual tracks (an ID can switch
  when people cross, hide, or leave frame), which is why each card shows a
  snapshot. States are smoothed to remove momentary flicker.</p>
  {overview}
  {_scene_section(pipe, profile, offset_s, start_dt)}
  {view_tabs}
  {time_view}
  <div id="peopleview">
  {filter_bar}
  {''.join(cards)}
  </div>
</div>
<script>
(function(){{
  var vid = document.getElementById('vid');
  var hint = document.getElementById('playhint');
  function seek(t){{
    if(!vid) return;
    vid.currentTime = Math.max(0, t);
    var p = vid.play(); if(p&&p.catch) p.catch(function(){{}});
    if(hint){{hint.classList.add('flash');
      hint.textContent='Seeking to '+t.toFixed(1)+'s…';
      setTimeout(function(){{hint.classList.remove('flash');}},900);}}
    // The player scrolls with the page now, so bring it back into view on
    // every seek — otherwise clicking a timeline far down does nothing visible.
    var pl=document.getElementById('player');
    if(pl) pl.scrollIntoView({{behavior:'smooth',block:'center'}});
  }}
  document.addEventListener('click',function(e){{
    var el=e.target.closest('[data-t]');
    if(!el) return;
    var t=parseFloat(el.getAttribute('data-t'));
    if(!isNaN(t)) seek(t);
  }});

  // ---- source toggle: swap stabilized/raw clip, keep position ----
  document.querySelectorAll('.srcbtn').forEach(function(b){{
    b.addEventListener('click',function(){{
      if(!vid) return;
      var at=vid.currentTime, playing=!vid.paused;
      document.querySelectorAll('.srcbtn').forEach(function(o){{
        o.classList.toggle('on', o===b);
      }});
      vid.src=b.getAttribute('data-src');
      vid.addEventListener('loadedmetadata',function once(){{
        vid.currentTime=at; if(playing) vid.play();
        vid.removeEventListener('loadedmetadata',once);
      }});
    }});
  }});

  // ---- filtering: hides event rows, then any track card left with none ----
  var fc=document.getElementById('f-class'), fl=document.getElementById('f-label'),
      ft=document.getElementById('f-track'), fd=document.getElementById('f-dur'),
      fr=document.getElementById('f-reset'), out=document.getElementById('f-count');
  function apply(){{
    if(!fc) return;
    var c=fc.value, l=fl.value, t=ft.value, d=parseFloat(fd.value)||0;
    var shownEv=0, shownTk=0;
    document.querySelectorAll('.trackcard').forEach(function(card){{
      var keep = !t || card.getAttribute('data-track')===t;
      var rows = card.querySelectorAll('tr.evrow'), any=0;
      rows.forEach(function(r){{
        var ok = (!c || r.getAttribute('data-class')===c)
              && (!l || r.getAttribute('data-label')===l)
              && (parseFloat(r.getAttribute('data-dur'))||0) >= d;
        r.style.display = ok ? '' : 'none';
        if(ok) any++;
      }});
      // With an event-level filter active, a card with no surviving events is
      // noise — hide it so the page shows only what matched.
      var filtering = c||l||d>0;
      var show = keep && (!filtering || any>0);
      card.style.display = show ? '' : 'none';
      if(show){{ shownTk++; shownEv+=any; }}
    }});
    out.textContent = shownTk+' track(s), '+shownEv+' event(s) shown';
  }}
  // ---- view switching: per-person cards vs the by-time table ----
  var peopleView=document.getElementById('peopleview'),
      timeView=document.getElementById('bytime');
  document.querySelectorAll('.vbtn').forEach(function(b){{
    b.addEventListener('click',function(){{
      document.querySelectorAll('.vbtn').forEach(function(o){{
        o.classList.toggle('on', o===b);
      }});
      var t = b.getAttribute('data-view')==='time';
      if(timeView) timeView.hidden = !t;
      if(peopleView) peopleView.hidden = t;
    }});
  }});

  // ---- click-to-sort on any table marked .sortable ----
  document.querySelectorAll('table.sortable th[data-sort]').forEach(function(th){{
    th.style.cursor='pointer';
    th.addEventListener('click',function(){{
      var table=th.closest('table'), body=table.tBodies[0],
          idx=Array.prototype.indexOf.call(th.parentNode.children, th),
          numeric=th.getAttribute('data-sort')==='num',
          asc=!(th.dataset.asc==='1');
      th.dataset.asc = asc?'1':'0';
      var rows=Array.prototype.slice.call(body.rows);
      rows.sort(function(a,b){{
        var x=a.cells[idx].textContent.trim(), y=b.cells[idx].textContent.trim();
        if(numeric){{ x=parseFloat(x)||0; y=parseFloat(y)||0; return asc?x-y:y-x; }}
        return asc ? x.localeCompare(y) : y.localeCompare(x);
      }});
      rows.forEach(function(r){{ body.appendChild(r); }});
    }});
  }});

  [fc,fl,ft,fd].forEach(function(el){{ if(el) el.addEventListener('input',apply); }});
  if(fr) fr.addEventListener('click',function(){{
    fc.value='';fl.value='';ft.value='';fd.value=0;apply();
  }});
  apply();
}})();
</script>
</body></html>"""

    out_path = Path(out_path)
    out_path.write_text(doc, encoding="utf-8")
    return out_path
