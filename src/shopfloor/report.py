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

from . import states
from .smoothing import segments_from_states

# State -> hex (from the BGR annotation colours, kept consistent).
_HEX = {s: "#%02x%02x%02x" % (c[2], c[1], c[0]) for s, c in states.COLORS.items()}
_DEFAULT_HEX = "#c800ff"


def _hex(state: str) -> str:
    return _HEX.get(state, _DEFAULT_HEX)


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


def _timeline_svg(frames, sm_states, fps, offset_s, hexfn=_hex,
                  width=760, height=34) -> str:
    """A horizontal strip coloured by state over time. Each segment is a button
    that seeks the video to its (video-relative) start time via data-t."""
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
        vt = max(0.0, seg["start_s"] - offset_s)
        parts.append(
            f'<rect class="seg" x="{x:.1f}" y="0" width="{w:.1f}" '
            f'height="{height}" fill="{hexfn(seg["state"])}" data-t="{vt:.2f}">'
            f'<title>{html.escape(seg["state"])} — click to seek to '
            f'{seg["start_s"]:.0f}s</title></rect>')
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


def _legend(labels_colors) -> str:
    items = []
    for lab, col in labels_colors:
        items.append(
            f'<span class="lg"><i style="background:{col}"></i>'
            f'{html.escape(lab)}</span>')
    return '<div class="legend">' + "".join(items) + "</div>"


def _scene_section(pipe, profile, offset_s) -> str:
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
      <div class="lbl">Staffing timeline (smoothed) — click to seek</div>
      {strip}
      {_legend([("STAFFED", _scene_hex(states.SCENE_STAFFED)),
                ("UNDERSTAFFED", _scene_hex(states.SCENE_UNDERSTAFFED))])}
      {chips_block}
    </section>"""


def build_report(pipe, profile, out_path: Path, events_df: pd.DataFrame,
                 video_name: str | None = None) -> Path:
    """Render the HTML report. ``pipe`` is a finished :class:`Pipeline`.

    ``video_name`` is the relative filename of the annotated video written next
    to the report; when given, the report embeds it and every timeline segment
    / event becomes a click-to-seek control.
    """
    fps = profile.fps
    per = 1.0 / fps
    smoothed = pipe.smoothed_track_states()

    # The annotated video starts at the processing range's first frame, so
    # absolute source times must be shifted back by this offset to seek it.
    offset_s = max(0, profile.process_range.start_frame) / fps

    # order tracks by advisory active time (most-present first)
    order = sorted(smoothed.keys(), key=lambda t: -len(smoothed[t][1]))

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

        # events for this track (clickable rows seek the video)
        ev = events_df[events_df["track_id"] == tid] if len(events_df) else events_df
        ev_rows = ""
        if len(ev):
            for _, r in ev.sort_values("start_s").head(30).iterrows():
                vt = max(0.0, float(r["start_s"]) - offset_s)
                ev_rows += (f'<tr class="seekrow" data-t="{vt:.2f}">'
                            f'<td>{html.escape(str(r["event"]))}</td>'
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
        cards.append(f"""
        <section class="card">
          <div class="hd">
            <div class="thumb">{f'<img src="{thumb}" alt="track {tid}">' if thumb else '<div class="noimg">no snapshot</div>'}</div>
            <div class="meta">
              <h2>Track {tid}</h2>
              <div class="kpi"><b>{active_pct:.0f}%</b><span>advisory active</span></div>
              <div class="sub">present {_fmt_hms(present_s)} &middot;
                seen {first_s:.0f}s–{last_s:.0f}s {wall}</div>
              <button class="chip" data-t="{seek_first:.2f}">▶ jump to first sighting</button>
            </div>
          </div>
          <div class="lbl">Time in state (smoothed)</div>
          {_breakdown_svg(counter, per)}
          <div class="lbl">Timeline — click to seek</div>
          {_timeline_svg(frames, sm, fps, offset_s)}
          <div class="cols">
            <div><div class="lbl">Breakdown</div>
              <table class="st"><tbody>{rows}</tbody></table></div>
            <div><div class="lbl">Notable events — click a row to seek</div>
              <table class="ev"><thead><tr><th>event</th><th>when</th>
                <th>dur</th></tr></thead><tbody>{ev_rows}</tbody></table></div>
          </div>
        </section>""")

    n_tracks = len(order)
    vid_name = html.escape(Path(profile.video_path).name)

    # ---- top KPI strip (dashboard feel) ----
    total_present_s = sum(len(smoothed[t][1]) for t in order) * per
    kpis = [("Tracks", str(n_tracks), "distinct visual tracks"),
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

    # player block (sticky) — only when we have an annotated video to point at
    if video_name:
        player = f"""
      <div class="player" id="player">
        <video id="vid" src="{html.escape(video_name)}" controls preload="metadata"></video>
        <div class="playhint" id="playhint">Click any timeline segment, event,
          or “jump” button below to seek here.</div>
      </div>"""
        player_note = ""
    else:
        player = ""
        player_note = ('<p class="note">Run with “Write annotated.mp4” enabled '
                       'to get an embedded, click-to-seek video here.</p>')

    legend = _legend([(s, _hex(s)) for s in states.ALL_STATES])

    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Activity report — {vid_name}</title>
<style>
:root{{--bg:#f4f5f7;--surface:#ffffff;--surface2:#fafbfc;--ink:#161a1e;
  --muted:#69707a;--line:#e6e8ec;--accent:#3b6ef5;--accent-ink:#fff;
  --shadow:0 1px 2px rgba(16,24,40,.06),0 8px 24px rgba(16,24,40,.06);}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0c0e12;--surface:#14171d;
  --surface2:#0f1217;--ink:#e9ebee;--muted:#9aa1ab;--line:#242832;
  --accent:#6f9dff;--shadow:0 1px 2px rgba(0,0,0,.4),0 12px 32px rgba(0,0,0,.35);}}}}
*{{box-sizing:border-box}}
html{{scroll-behavior:smooth}}
body{{margin:0;background:var(--bg);color:var(--ink);
  font:14px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
  padding:0 20px 64px}}
.wrap{{max-width:900px;margin:0 auto}}
header.top{{position:sticky;top:0;z-index:20;background:var(--bg);
  padding:20px 0 12px;margin:0 auto}}
h1{{font-size:22px;margin:0;letter-spacing:-.01em}}
.subline{{color:var(--muted);font-size:12.5px;margin-top:3px}}
.player{{position:sticky;top:84px;z-index:15;margin:12px auto 20px;
  background:var(--surface);border:1px solid var(--line);border-radius:14px;
  padding:10px;box-shadow:var(--shadow)}}
.player video{{width:100%;max-height:52vh;border-radius:9px;display:block;
  background:#000}}
.playhint{{color:var(--muted);font-size:12px;padding:8px 4px 2px}}
.playhint.flash{{color:var(--accent);font-weight:600}}
.note{{color:var(--muted);font-size:12.5px;margin:10px auto;max-width:900px;
  border-left:3px solid var(--accent);padding:8px 12px;background:var(--surface);
  border-radius:0 8px 8px 0}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
  gap:12px;margin:4px 0 14px}}
.stat{{background:var(--surface);border:1px solid var(--line);border-radius:12px;
  padding:14px 16px;box-shadow:var(--shadow)}}
.stat-v{{font-size:24px;font-weight:700;letter-spacing:-.02em;line-height:1.1}}
.stat-k{{font-size:12px;font-weight:600;margin-top:3px}}
.stat-s{{font-size:11.5px;color:var(--muted);margin-top:1px}}
.legend{{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0;font-size:12px}}
.legend .lg{{display:inline-flex;align-items:center;gap:5px;color:var(--muted)}}
.legend i,.st i{{width:11px;height:11px;border-radius:3px;display:inline-block}}
.card{{margin:0 auto 18px;background:var(--surface);border:1px solid var(--line);
  border-radius:14px;padding:18px;box-shadow:var(--shadow)}}
.card.scene{{border-color:color-mix(in srgb,var(--accent) 40%,var(--line))}}
.hd{{display:flex;gap:16px;align-items:center;margin-bottom:2px}}
.tag{{display:inline-block;font-size:10px;font-weight:700;letter-spacing:.08em;
  color:var(--accent);background:color-mix(in srgb,var(--accent) 14%,transparent);
  padding:2px 8px;border-radius:999px;margin-bottom:6px}}
.thumb img{{height:124px;border-radius:10px;display:block}}
.thumb .noimg{{height:124px;width:84px;display:flex;align-items:center;
  justify-content:center;background:var(--bg);color:var(--muted);
  border-radius:10px;font-size:11px;text-align:center}}
.meta h2{{margin:0;font-size:18px}}
.kpi{{display:flex;align-items:baseline;gap:7px;margin:3px 0}}
.kpi b{{font-size:28px;color:var(--accent);letter-spacing:-.02em}}
.kpi span{{color:var(--muted);font-size:12px}}
.sub{{color:var(--muted);font-size:12px;margin-bottom:8px}}
.muted{{color:var(--muted)}}
.lbl{{font-size:11px;text-transform:uppercase;letter-spacing:.05em;
  color:var(--muted);margin:14px 0 5px;font-weight:600}}
svg.tl,svg.bd{{border-radius:6px;display:block;background:var(--surface2);
  border:1px solid var(--line)}}
svg.tl .seg{{cursor:pointer;transition:opacity .12s}}
svg.tl:hover .seg{{opacity:.55}}
svg.tl .seg:hover{{opacity:1;stroke:var(--ink);stroke-width:1.5}}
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
tr.seekrow{{cursor:pointer}}
tr.seekrow:hover td{{background:color-mix(in srgb,var(--accent) 12%,transparent)}}
</style></head><body>
<div class="wrap">
  <header class="top">
    <h1>Shop-floor activity report</h1>
    <div class="subline">{vid_name} &middot; {n_tracks} tracks &middot;
      fps {fps:.1f}</div>
  </header>
  {player}
  {kpi_strip}
  {legend}
  {player_note}
  <p class="note"><b>Observed behaviour only — advisory, not a productivity or
  employee verdict.</b> Track IDs are temporary visual tracks (an ID can switch
  when people cross, hide, or leave frame), which is why each card shows a
  snapshot. States are smoothed to remove momentary flicker.</p>
  {_scene_section(pipe, profile, offset_s)}
  {''.join(cards)}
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
    var pl=document.getElementById('player');
    if(pl) pl.scrollIntoView({{behavior:'smooth',block:'nearest'}});
  }}
  document.addEventListener('click',function(e){{
    var el=e.target.closest('[data-t]');
    if(!el) return;
    var t=parseFloat(el.getAttribute('data-t'));
    if(!isNaN(t)) seek(t);
  }});
}})();
</script>
</body></html>"""

    out_path = Path(out_path)
    out_path.write_text(doc, encoding="utf-8")
    return out_path
