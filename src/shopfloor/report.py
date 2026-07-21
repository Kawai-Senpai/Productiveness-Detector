"""Per-person HTML report.

Self-contained (no external libs/CDNs): inline CSS, inline SVG charts, and
base64-embedded track thumbnails so the file opens anywhere. For each track it
shows a snapshot ("who this is"), a state breakdown bar, a timeline strip
(smoothed states across time), advisory active %, and its notable events.

Everything is advisory and labelled as observed behaviour — never an employee
verdict. Track IDs are temporary visual tracks, not identities; the snapshot is
there precisely because the number alone means nothing.
"""

from __future__ import annotations

import base64
import html
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import states
from .smoothing import segments_from_states

# State -> hex (from the BGR annotation colours, kept consistent).
_HEX = {s: "#%02x%02x%02x" % (c[2], c[1], c[0]) for s, c in states.COLORS.items()}
_DEFAULT_HEX = "#c800ff"


def _hex(state: str) -> str:
    return _HEX.get(state, _DEFAULT_HEX)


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


def _timeline_svg(frames, sm_states, fps, width=760, height=34) -> str:
    """A horizontal strip coloured by state over time."""
    if not frames:
        return ""
    f0, f1 = frames[0], frames[-1]
    span = max(1, f1 - f0)
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
             f'height="{height}" preserveAspectRatio="none" '
             f'role="img" class="tl">']
    for seg in segments_from_states(frames, sm_states, fps):
        x = (seg["start_frame"] - f0) / span * width
        w = max(0.5, (seg["end_frame"] - seg["start_frame"] + 1) / span * width)
        parts.append(
            f'<rect x="{x:.1f}" y="0" width="{w:.1f}" height="{height}" '
            f'fill="{_hex(seg["state"])}"><title>{html.escape(seg["state"])} '
            f'{seg["start_s"]:.0f}-{seg["end_s"]:.0f}s</title></rect>')
    parts.append("</svg>")
    return "".join(parts)


def _breakdown_svg(counter: Counter, per: float, width=760, height=26) -> str:
    """A single stacked bar of time-in-state."""
    total = sum(counter.values())
    if total == 0:
        return ""
    x = 0.0
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
             f'height="{height}" preserveAspectRatio="none" class="bd">']
    for s in states.ALL_STATES:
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


def _legend() -> str:
    items = []
    for s in states.ALL_STATES:
        items.append(
            f'<span class="lg"><i style="background:{_hex(s)}"></i>'
            f'{html.escape(s)}</span>')
    return '<div class="legend">' + "".join(items) + "</div>"


def _fmt_hms(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


def build_report(pipe, profile, out_path: Path, events_df: pd.DataFrame) -> Path:
    """Render the HTML report. ``pipe`` is a finished :class:`Pipeline`."""
    fps = profile.fps
    per = 1.0 / fps
    smoothed = pipe.smoothed_track_states()

    # order tracks by advisory active time (most-present first)
    order = sorted(smoothed.keys(),
                   key=lambda t: -len(smoothed[t][1]))

    start_dt = None
    try:
        from .admin import parse_start_datetime
        start_dt = parse_start_datetime(profile.video_path)
    except Exception:
        pass

    cards = []
    for tid in order:
        frames, sm = smoothed[tid]
        if not frames:
            continue
        counter = Counter(sm)
        prod = (counter.get(states.WORKING, 0)
                + counter.get(states.TRANSIT, 0)) * per
        review = sum(counter.get(s, 0) for s in (
            states.WAITING, states.IDLE, states.GROUP_INTERACTION,
            states.REPEATED_MOVEMENT, states.POSSIBLE_PHONE)) * per
        scored = prod + review
        active_pct = (100 * prod / scored) if scored else 0.0
        present_s = len(frames) * per
        first_s, last_s = frames[0] * per, (frames[-1] + 1) * per

        snap = pipe.snapshots.get(tid)
        thumb = _thumb_data_uri(snap[1]) if snap else ""

        # top states table
        rows = "".join(
            f'<tr><td><i style="background:{_hex(s)}"></i>{html.escape(s)}</td>'
            f'<td>{counter.get(s,0)*per:.1f}s</td></tr>'
            for s in states.ALL_STATES if counter.get(s, 0))

        # events for this track
        ev = events_df[events_df["track_id"] == tid] if len(events_df) else events_df
        ev_rows = ""
        if len(ev):
            for _, r in ev.sort_values("start_s").head(30).iterrows():
                ev_rows += (f'<tr><td>{html.escape(str(r["event"]))}</td>'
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

        cards.append(f"""
        <section class="card">
          <div class="hd">
            <div class="thumb">{f'<img src="{thumb}" alt="track {tid}">' if thumb else '<div class="noimg">no snapshot</div>'}</div>
            <div class="meta">
              <h2>Track {tid}</h2>
              <div class="kpi"><b>{active_pct:.0f}%</b><span>advisory active</span></div>
              <div class="sub">present {_fmt_hms(present_s)} &middot;
                seen {first_s:.0f}s–{last_s:.0f}s {wall}</div>
            </div>
          </div>
          <div class="lbl">Time in state (smoothed)</div>
          {_breakdown_svg(counter, per)}
          <div class="lbl">Timeline</div>
          {_timeline_svg(frames, sm, fps)}
          <div class="cols">
            <div><div class="lbl">Breakdown</div>
              <table class="st"><tbody>{rows}</tbody></table></div>
            <div><div class="lbl">Notable events</div>
              <table class="ev"><thead><tr><th>event</th><th>when</th>
                <th>dur</th></tr></thead><tbody>{ev_rows}</tbody></table></div>
          </div>
        </section>""")

    n_tracks = len(order)
    vid_name = html.escape(Path(profile.video_path).name)
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Activity report — {vid_name}</title>
<style>
:root{{--bg:#f6f7f9;--surface:#fff;--ink:#1a1d21;--muted:#6b7280;
  --line:#e5e7eb;--accent:#2563eb;}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0f1115;--surface:#171a1f;
  --ink:#e8eaed;--muted:#9aa0a8;--line:#272b31;--accent:#5b9dff;}}}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);
  font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;padding:24px}}
h1{{font-size:20px;margin:0 0 4px}}
.head{{max-width:820px;margin:0 auto 20px}}
.note{{color:var(--muted);font-size:12.5px;margin:8px 0 0;
  border-left:3px solid var(--accent);padding:6px 10px;background:var(--surface)}}
.legend{{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0;font-size:12px}}
.legend .lg,.st i,.lg i{{display:inline-flex;align-items:center;gap:5px}}
.legend i,.st i{{width:11px;height:11px;border-radius:2px;display:inline-block}}
.card{{max-width:820px;margin:0 auto 18px;background:var(--surface);
  border:1px solid var(--line);border-radius:12px;padding:16px}}
.hd{{display:flex;gap:14px;align-items:center;margin-bottom:6px}}
.thumb img{{height:120px;border-radius:8px;display:block}}
.thumb .noimg{{height:120px;width:80px;display:flex;align-items:center;
  justify-content:center;background:var(--bg);color:var(--muted);
  border-radius:8px;font-size:11px;text-align:center}}
.meta h2{{margin:0;font-size:17px}}
.kpi{{display:flex;align-items:baseline;gap:6px;margin:2px 0}}
.kpi b{{font-size:26px;color:var(--accent)}}
.kpi span{{color:var(--muted);font-size:12px}}
.sub{{color:var(--muted);font-size:12px}}
.muted{{color:var(--muted)}}
.lbl{{font-size:11px;text-transform:uppercase;letter-spacing:.04em;
  color:var(--muted);margin:12px 0 4px}}
svg.tl,svg.bd{{border-radius:5px;display:block;background:var(--bg)}}
.cols{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:8px}}
@media(max-width:640px){{.cols{{grid-template-columns:1fr}}}}
table{{width:100%;border-collapse:collapse;font-size:12.5px}}
th,td{{text-align:left;padding:3px 6px;border-bottom:1px solid var(--line)}}
th{{color:var(--muted);font-weight:600}}
.st td:last-child,.ev td:last-child{{text-align:right;color:var(--muted)}}
</style></head><body>
<div class="head">
  <h1>Shop-floor activity report</h1>
  <div class="muted">{vid_name} &middot; {n_tracks} tracks &middot;
    fps {fps:.1f}</div>
  {_legend()}
  <p class="note"><b>Observed behaviour only — advisory, not a productivity or
  employee verdict.</b> Track IDs are temporary visual tracks (an ID can switch
  when people cross, hide, or leave frame), which is why each card shows a
  snapshot. States are smoothed to remove momentary flicker.</p>
</div>
{''.join(cards)}
</body></html>"""

    out_path = Path(out_path)
    out_path.write_text(doc, encoding="utf-8")
    return out_path
