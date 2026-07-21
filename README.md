# Shop-floor Activity Estimator

Fixed-camera **activity estimator** for a machine shop. It reports *observable
behaviours* — not employee productivity. Someone standing still might be waiting
for a machine cycle, checking measurements, or doing nothing; the pixels can't
tell you which. So this tool detects behaviour and maps it to
`productive / review / unknown` **advisorily**, at the reporting layer only. It
never emits an "UNPRODUCTIVE" verdict, and track IDs are temporary, not employee
identities.

## What it does

- Person detection + **ByteTrack** persistent IDs (Ultralytics YOLO11)
- Rectangular **work / walkway / neutral zones**
- Frame-to-frame **motion** + **idle timers**
- Optional **floor perspective transform** (pixels → metres) for:
  - **DBSCAN grouping** (`GROUP_INTERACTION`)
  - **trajectory efficiency** (`REPEATED_MOVEMENT`)
- Optional experimental **phone detection** on upscaled foreground crops

### Behaviour states
`WORKING`, `WAITING`, `TRANSIT`, `IDLE`, `GROUP_INTERACTION`,
`REPEATED_MOVEMENT`, `POSSIBLE_PHONE_INTERACTION`, `UNKNOWN`.

### Outputs (in `output/`)
`annotated.mp4`, `timeline.csv` (per-second), `track_summary.csv`, `events.csv`.

## Layout

```
src/shopfloor/       package
  paths.py           forces ALL caches into the project (.cache/), never AppData
  profile.py         per-video profile (zones, floor, thresholds, range) as JSON
  geometry.py        floor transform + trajectory metrics
  states.py          behaviour states + advisory productivity mapping
  pipeline.py        detect+track+classify+annotate; CLI: shopfloor-run
  gui_canvas.py      interactive zone / floor marking widget
  gui_worker.py      QThread that runs the pipeline with live preview
  admin.py           the admin GUI; CLI: shopfloor-admin
models/              YOLO weights (yolo11n.pt) — local, git-ignored
profiles/            per-video profiles, auto-selected by filename
tests/inputs/        input videos
data/                app storage (sqlite etc.), free to use
output/              generated results
.cache/              all framework + uv caches (git-ignored)
```

## Setup

```powershell
# uv cache stays in-project (not AppData)
$env:UV_CACHE_DIR = "$PWD\.cache\uv"
uv venv --python 3.12
uv pip install --index-strategy unsafe-best-match `
  --extra-index-url https://download.pytorch.org/whl/cu126 -e .
```

## Use

**Admin GUI** (mark zones, tune, pick a range, run with live preview, review):

```powershell
uv run shopfloor-admin
```

Workflow: Open video → (profile auto-loads if it exists) → scrub to a clear
frame → draw work zones → optionally pick 4 floor points + enable transform →
tune thresholds → **Run / Review** tab → pick a short frame range for quick
tests → Run. The profile auto-saves per video.

**Headless CLI** (uses the saved profile; run a slice for a quick test):

```powershell
uv run shopfloor-run tests/inputs/your_video.mp4 --start 0 --end 1080
```

## Honest limits

- Rear-of-frame workers are tiny/occluded: expect unstable IDs, poses, phones there.
- Phone detection is experimental — report as "possible phone interaction, review
  recommended", never as fact.
- Validate before trusting: hand-label ~120 five-second chunks and compare,
  focusing on false `IDLE`.
- **Licensing:** Ultralytics code/weights are AGPL-3.0 or Enterprise. Fine for a
  prototype; check the licence before shipping inside closed commercial software.
