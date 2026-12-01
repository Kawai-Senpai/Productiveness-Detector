"""Render the safety dashboard inside the video report."""

from __future__ import annotations

import math
from collections import Counter

from . import ppe


def _clock(seconds: float) -> str:
    minutes, tenths = divmod(round(seconds * 10), 600)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{tenths / 10:04.1f}"


def _percentage(value: float | None) -> str:
    return f"{value:.1f}%" if value is not None and math.isfinite(value) else "—"


def _timeline(timeline, offset: float, end: float) -> str:
    duration = end - offset
    step = next((s for s in (1, 2, 5, 10, 15, 30, 60, 120, 300)
                 if s * 80 >= duration), math.ceil(duration / 80))
    count = max(1, math.ceil(duration / step))
    bins = {gear: [Counter() for _ in range(count)] for gear in ppe.GEAR}
    for row in timeline.itertuples(index=False):
        first = max(0, int((row.start_s - offset) / step))
        stop = min(count, math.ceil((row.end_s - offset) / step))
        for i in range(first, stop):
            start = offset + i * step
            seconds = max(0.0, min(row.end_s, start + step) - max(row.start_s, start))
            for gear in ppe.GEAR:
                bins[gear][i][getattr(row, gear)] += seconds
    tracks = []
    for gear in ppe.GEAR:
        cells = []
        for i, observation in enumerate(bins[gear]):
            total = sum(observation.values())
            start = offset + i * step
            if total <= 0:
                cells.append('<span class="ppe-bin ppe-empty"></span>')
                continue
            values = ", ".join(f"{observation[state]:.1f}s {state}" for state in ppe.COLORS)
            label = f"{gear.title()}, {_clock(start)} to {_clock(min(start + step, end))}, {values}"
            colors = "".join(
                f'<span style="flex:{100 * observation[state] / total:.5f};background:{color}"></span>'
                for state, color in ppe.COLORS.items() if observation[state] > 0
            )
            cells.append(
                f'<button type="button" class="ppe-bin" data-t="{i * step:.3f}" '
                f'title="{label}" aria-label="{label}">{colors}</button>'
            )
        tracks.append(
            f'<div class="ppe-lane"><b>{gear.title()}</b><div class="ppe-bins">'
            f'{"".join(cells)}</div></div>'
        )
    return f"""
      <div class="ppe-scale"><span>{_clock(offset)}</span><span>{_clock(end)}</span></div>
      {"".join(tracks)}
      <p class="sub">Each column shows the share of tracked person-time in a
        {step:g}s window. Select a column to review the video.</p>
    """


def safety_dashboard(timeline, events, offset: float, person_name) -> str:
    if timeline is None:
        return ""
    summary = ppe.summary(timeline, events)
    missing = events[events["event"].isin(ppe.EVENT_NAMES)].sort_values("start_s")
    cards = []
    for row in summary.itertuples(index=False):
        cards.append(f"""
        <div class="ppe-metric">
          <h3>{row.gear.title()}</h3>
          <div class="ppe-primary">{_percentage(row.worn_pct_of_verified)}</div>
          <div class="sub">Worn when verifiable</div>
          <dl>
            <div><dt>Coverage</dt><dd>{_percentage(row.coverage_pct)}</dd></div>
            <div><dt>Missing episodes</dt><dd>{row.missing_episodes}</dd></div>
            <div><dt>Tracks flagged</dt><dd>{row.tracks_with_missing}</dd></div>
            <div><dt>Missing person-time</dt><dd>{row.missing_person_seconds:.1f}s</dd></div>
            <div><dt>Worn person-time</dt><dd>{row.worn_person_seconds:.1f}s</dd></div>
            <div><dt>Unverified person-time</dt><dd>{row.unverified_person_seconds:.1f}s</dd></div>
          </dl>
        </div>
        """)
    chart = ""
    if not timeline.empty:
        end = float(timeline["end_s"].max())
        chart = _timeline(timeline, offset, end) if end > offset else ""
    legend = "".join(
        f'<span><i style="background:{color}"></i>{state.title()}</span>'
        for state, color in ppe.COLORS.items()
    )
    entries = []
    tracks = {}
    for row in missing.itertuples(index=False):
        name = person_name(row.track_id)
        track = f"{name} (#{row.track_id})"
        tracks[row.track_id] = track
        entries.append(
            f'<tr data-gear="{row.event}" data-track="{row.track_id}">'
            f'<td><button type="button" class="chip" data-t="{max(0, row.start_s - offset):.3f}">'
            f'{_clock(row.start_s)}</button></td><td>{_clock(row.end_s)}</td>'
            f'<td>{ppe.EVENT_NAMES[row.event]}</td><td>{track}</td>'
            f'<td>{row.duration_s:.1f}s</td></tr>'
        )
    episodes = '<p class="sub">No missing-equipment episodes were detected.</p>'
    if entries:
        track_options = "".join(f'<option value="{tid}">{track}</option>'
                                for tid, track in sorted(tracks.items()))
        episodes = f"""
          <div class="ppe-filters">
            <label>Equipment <select id="ppe-gear">
              <option value="">All</option>
              <option value="{ppe.EVENTS['helmet']}">Helmet</option>
              <option value="{ppe.EVENTS['vest']}">Vest</option>
            </select></label>
            <label>Track <select id="ppe-track">
              <option value="">All</option>{track_options}
            </select></label>
            <span id="ppe-count" aria-live="polite">{len(entries)} episodes</span>
          </div>
          <div class="ppe-table"><table><thead><tr><th>Start</th><th>End</th>
            <th>Observation</th><th>Track</th><th>Duration</th></tr></thead>
            <tbody>{"".join(entries)}</tbody></table></div>
          {FILTER_SCRIPT}
        """
    return f"""
    <section class="card ppe-dashboard" id="safety">
      <h2>Safety equipment</h2>
      <div class="ppe-metrics">{"".join(cards)}</div>
      <p class="sub">Coverage is the share of tracked person-time with a worn or missing
        observation. Unverified time is excluded from the worn percentage.</p>
      <h3>Safety timeline</h3>
      <div class="ppe-legend">{legend}</div>
      {chart or '<p class="sub">No tracked people in this range.</p>'}
      <h3>Missing-equipment episodes</h3>
      {episodes}
    </section>
    """


STYLES = """
.ppe-dashboard,.ppe-dashboard h2{scroll-margin-top:106px}
.ppe-dashboard h2{margin-bottom:10px;font-size:20px}
header.top a[href="#safety"]{color:var(--accent);font-size:13px;font-weight:600}
.ppe-dashboard .ppe-metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(245px,100%),1fr));gap:12px}
.ppe-dashboard h3{font-size:14px;margin:14px 0 6px}
.ppe-metric{background:var(--surface2);border:1px solid var(--line);border-radius:10px;padding:10px 14px}
.ppe-metric h3{margin:0;color:var(--muted)}
.ppe-primary{font-size:28px;font-weight:700;font-variant-numeric:tabular-nums}
.ppe-metric dl{margin:8px 0 0;font-size:12px}
.ppe-metric dl div{display:flex;justify-content:space-between;gap:6px;padding:4px 0;border-top:1px solid var(--line)}
.ppe-metric dt{color:var(--muted)}
.ppe-metric dd{margin:0;font-variant-numeric:tabular-nums}
.ppe-legend{display:flex;flex-wrap:wrap;gap:14px;color:var(--muted);font-size:12px}
.ppe-legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px}
.ppe-scale{display:flex;justify-content:space-between;margin:8px 0 2px 58px;font-size:11px;color:var(--muted)}
.ppe-lane{display:grid;grid-template-columns:52px minmax(0,1fr);gap:6px;align-items:center;margin:4px 0;font-size:12px}
.ppe-bins{display:flex;gap:1px;background:var(--surface2);height:28px;border-radius:4px}
.ppe-bin{flex:1;min-width:0;border:0;padding:0;display:flex;flex-direction:column;background:transparent}
button.ppe-bin{cursor:pointer}
button.ppe-bin:hover,button.ppe-bin:focus-visible{outline:2px solid var(--accent);z-index:1}
.ppe-table{overflow:auto;max-height:320px}
.ppe-table thead{position:sticky;top:0;background:var(--surface)}
.ppe-table td{white-space:nowrap}
.ppe-filters{display:flex;align-items:center;flex-wrap:wrap;gap:10px;margin:6px 0 9px;font-size:12px;color:var(--muted)}
.ppe-filters select{font:inherit;color:var(--ink);background:var(--surface2);border:1px solid var(--line);border-radius:6px;padding:4px 7px;margin-left:3px}
@media(max-width:640px){.ppe-dashboard,.ppe-dashboard h2{scroll-margin-top:126px}}
"""

FILTER_SCRIPT = """
<script>
(() => {
  const gear = document.getElementById('ppe-gear');
  const track = document.getElementById('ppe-track');
  const rows = [...document.querySelectorAll('#safety .ppe-table tbody tr')];
  const count = document.getElementById('ppe-count');
  const filter = () => {
    let visible = 0;
    for (const row of rows) {
      row.hidden = (gear.value && row.dataset.gear !== gear.value)
                || (track.value && row.dataset.track !== track.value);
      if (!row.hidden) visible += 1;
    }
    count.textContent = visible + ' of ' + rows.length + ' episodes';
  };
  gear.addEventListener('change', filter);
  track.addEventListener('change', filter);
})();
</script>
"""
