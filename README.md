<div align="center">

# Shop-floor Activity

### Fixed-camera activity analysis for machine shops

**Detect observable on-floor behaviours, review the evidence, and export a clear activity report.**

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="Ultralytics" src="https://img.shields.io/badge/Computer%20vision-Ultralytics-111827">
  <img alt="Desktop app" src="https://img.shields.io/badge/Desktop%20UI-PySide6-41CD52?logo=qt&logoColor=white">
  <img alt="GPU optional" src="https://img.shields.io/badge/GPU-CUDA%20optional-76B900?logo=nvidia&logoColor=white">
</p>

</div>

> [!IMPORTANT]
> This is an **activity-observation assistant**, not an employee-performance system. It detects patterns visible in video; it cannot know why a person is stationary, moving, waiting, or interacting. Track IDs are temporary technical identifiers—not identities—and every interpretation should be reviewed by a human with knowledge of the work.

## Why Shop-floor Activity?

Shop-floor Activity turns a fixed-camera video into a reviewable record of what is *observable*: people at workstations, people moving through a walkway, sustained stillness, group proximity, repeated paths, and possible phone-related signals. It combines person tracking, user-drawn context, configurable rules, and a self-contained visual report—so the output stays connected to the video evidence.

| Built for | Not designed for |
| --- | --- |
| Reviewing camera footage at a workstation or production area | Making automatic HR, disciplinary, payroll, or safety decisions |
| Testing hypotheses about layout, coverage, queues, and flow | Identifying employees or inferring intent from pixels |
| Exporting transparent clips, event rows, and summaries | Treating a model label as ground truth |

## Highlights

- **Interactive desktop workflow** — open a clip, scrub to a reference frame, configure a range, run analysis, and inspect live output without leaving the app.
- **Context-aware zones** — mark polygonal work, walkway, and neutral areas directly on the video.
- **Persistent person tracks** — Ultralytics detection and ByteTrack association give each visible person a temporary track ID.
- **Configurable behaviour logic** — classify workstation activity, waiting, transit, idle time, group interaction, repeated movement, and experimental phone signals.
- **Perspective-aware metrics** — optionally map a floor quadrilateral to metres for better proximity grouping and trajectory analysis.
- **Pose-rule playground** — test pose detection on the current frame, load starter rules, and create or tune your own.
- **Evidence-first reporting** — produce annotated/stabilized video, an interactive HTML report, CSV tables, and an Excel workbook from the GUI.
- **Safety equipment review** — check tracked people for hard hats and high-visibility vests, then review missing-equipment episodes and coverage in the safety dashboard.
- **Reusable camera presets** — save zones, models, thresholds, rules, and recent videos as named presets for a fixed camera view.

## At a glance

```text
Video clip
   │
   ├── draw context: work / walkway / neutral zones
   ├── optionally calibrate floor perspective
   └── choose thresholds, model quality, rules, and analysis range
   │
   ▼
detect people → maintain temporary tracks → classify observable behaviour
   │
   ▼
annotated video + event evidence + tables + interactive HTML report
```

## Gallery

### Safety demo

The camera preset adds helmet and vest observations alongside activity, pose, and staffing. The short demo shows a worker with a bare head and no vest next to a worker wearing a helmet. Open the report and select a safety episode to jump to the annotated footage.

[Interactive demo report](assets/safety-demo/sample/report.html) · [Safety close-up](assets/safety-demo/videos/safety-closeup.mp4) · [Annotated evidence PDF](assets/safety-demo/annotated-evidence.pdf) · [Presentation assets](assets/safety-demo/README.md)

<p align="center">
  <img src="assets/safety-demo/screenshots/annotated-safety.jpg" alt="Shop-floor view with red boxes around a bare head and torsos without safety vests, and green boxes around visible hard hats" width="49%">
  <img src="assets/safety-demo/screenshots/sample-report-safety.jpg" alt="Safety dashboard with helmet and vest coverage, a color-coded timeline, and seekable missing-equipment episodes" width="49%">
</p>

### 1. Set up the camera context

Draw zones around stations and walkways, exclude irrelevant areas, and optionally define a floor transform for metre-based proximity and paths.

<p align="center">
  <img src="docs/screenshots/Screenshot%20%282628%29.png" alt="Setup tab showing work, walkway, and floor regions drawn over a machine-shop camera frame" width="49%">
  <img src="docs/screenshots/Screenshot%20%282629%29.png" alt="Run and Review tab showing a selected processing range and live annotated camera preview" width="49%">
</p>

### 2. Make the logic fit the site

Priority and classification are editable per preset. Pose rules can be loaded, tested on a reference frame, enabled or disabled, and extended with custom rules.

<p align="center">
  <img src="docs/screenshots/Screenshot%20%282630%29.png" alt="Priority tab showing configurable behaviour-label ordering and classification" width="49%">
  <img src="docs/screenshots/Screenshot%20%282631%29.png" alt="Poses tab showing available rules and a live pose test on the camera frame" width="49%">
</p>

### 3. Review the evidence as it runs

The live view overlays zones, scene coverage, temporary IDs, skeletons, and current labels. Track summaries and detected event spans remain visible beside the preview.

<p align="center">
  <img src="docs/screenshots/Screenshot%20%282632%29.png" alt="Completed analysis showing an annotated preview, track summary, and generated output files" width="49%">
  <img src="docs/screenshots/Screenshot%20%282633%29.png" alt="Live activity analysis showing event-table results beside the annotated preview" width="49%">
</p>

### Tracking evidence: detector, pose, and association

These close-ups use actual frames from the sample video at the 35-minute mark. The first image shows the detector's full output for the scene; the second follows one continuous ByteTrack ID, with its model-derived bounding boxes, pose keypoints, and foot-point motion across frames.

<p align="center">
  <img src="docs/generated/35min-all-detections.png" alt="All person detections from four sample-video frames near the 35-minute mark" width="49%">
  <img src="docs/generated/person-tracking-closeup.png" alt="A continuous ByteTrack identity with detector boxes, pose keypoints, and foot-point motion across four real video frames" width="49%">
</p>

### 4. Explore the generated activity report

The self-contained report brings a visual scene timeline, person/track detail, event evidence, charts, and review filters together in one browser-friendly artifact.

<p align="center">
  <img src="docs/screenshots/Screenshot%202026-07-22%20at%2008-50-57%20Activity%20report%20%E2%80%94%20kul_ch38_20260717150232_20260717161531.mp4.png" alt="Activity report overview" width="32%">
  <img src="docs/screenshots/Screenshot%202026-07-22%20at%2008-51-04%20Activity%20report%20%E2%80%94%20kul_ch38_20260717150232_20260717161531.mp4.png" alt="Activity report summary and timeline" width="32%">
  <img src="docs/screenshots/Screenshot%202026-07-22%20at%2008-51-18%20Activity%20report%20%E2%80%94%20kul_ch38_20260717150232_20260717161531.mp4.png" alt="Activity report event review" width="32%">
</p>

<p align="center">
  <img src="docs/screenshots/Screenshot%202026-07-22%20at%2008-51-34%20Activity%20report%20%E2%80%94%20kul_ch38_20260717150232_20260717161531.mp4.png" alt="Activity report track details" width="32%">
  <img src="docs/screenshots/Screenshot%202026-07-22%20at%2008-51-45%20Activity%20report%20%E2%80%94%20kul_ch38_20260717150232_20260717161531.mp4.png" alt="Activity report chart view" width="32%">
  <img src="docs/screenshots/Screenshot%202026-07-22%20at%2009-55-18%20Activity%20report%20%E2%80%94%20kul_ch38_20260717150232_20260717161531.mp4.png" alt="Activity report filtered evidence view" width="32%">
</p>

<p align="center">
  <img src="docs/screenshots/Screenshot%202026-07-22%20at%2009-55-28%20Activity%20report%20%E2%80%94%20kul_ch38_20260717150232_20260717161531.mp4.png" alt="Activity report individual track cards" width="32%">
  <img src="docs/screenshots/Screenshot%202026-07-22%20at%2009-55-39%20Activity%20report%20%E2%80%94%20kul_ch38_20260717150232_20260717161531.mp4.png" alt="Activity report timeline evidence" width="32%">
  <img src="docs/screenshots/Screenshot%202026-07-22%20at%2010-32-00%20Activity%20report%20%E2%80%94%20kul_ch38_20260717150232_20260717161531.mp4.png" alt="Activity report export and review view" width="32%">
</p>

## Quick start

### Prerequisites

- Python **3.10+** (3.12 recommended)
- [`uv`](https://docs.astral.sh/uv/) for environment and package management
- An NVIDIA GPU and compatible CUDA/PyTorch build are recommended for practical processing times, but the application can be configured around the available environment
- A video from a **fixed camera**; changing the camera view requires revisiting zones and calibration

### Install

```powershell
# Keep uv's cache inside the repository rather than in AppData.
$env:UV_CACHE_DIR = "$PWD\.cache\uv"

uv venv --python 3.12
uv pip install --index-strategy unsafe-best-match `
  --extra-index-url https://download.pytorch.org/whl/cu126 -e .
```

Place model weights in `models/` if they are not already available. Weights are deliberately local-only because they are large and subject to their own licence terms.

### Launch the desktop app

```powershell
uv run shopfloor-admin
```

### Run a saved preset from the command line

```powershell
# Process a short frame slice for a quick validation run.
uv run shopfloor-run tests/inputs/your_video.mp4 --preset my-camera --start 0 --end 1080

# Generate tables and report without writing an annotated video.
uv run shopfloor-run tests/inputs/your_video.mp4 --preset my-camera --no-video
```

If no preset is available, the CLI uses defaults with no zones. Use the desktop app first when you want zone-aware interpretation.

### Safety equipment dashboard

Place the BuildVision PPE checkpoint in `models/` as `buildvision-hazards-v0.3.pt`. The model card lists its license as AGPL-3.0. [BuildVision PPE checkpoint](https://huggingface.co/constructelligence/construction-site-safety-hazards/blob/79673cf/buildvision-hazards-v0.3.pt)

In the desktop app, load `demo-lite` or `kul_ch38` for the bundled camera, or enable **Check helmets and safety vests** under **Setup → Safety equipment**. Custom weights must cover explicit worn and missing classes for both items.

This command previews the calibrated settings on a short section of the camera recording.

```powershell
uv run shopfloor-run tests/input/kul_ch38_20260717150232_20260717161531.mp4 --preset demo-lite --start 69822 --end 69912
```

Use `--ppe` to turn the checks on for a different preset, or `--no-ppe` to run an activity-only analysis. Use **Full video** to select the complete range in the desktop app, or pass `--start 0 --end -1` on the CLI. In **Run / Review**, the **Safety** tab shows the metrics and **Open safety dashboard** opens the report. Filter missing-equipment episodes by equipment or track, and select a row to seek to the corresponding footage.

The dashboard shows worn, missing, and unverified person-time for each item. Coverage is the share of tracked person-time with enough evidence to call the item worn or missing. The worn percentage uses only that verified time. Distant or occluded workers can remain unverified.

## Recommended workflow

1. **Open a representative clip** in the Admin app and scrub to a clean frame.
2. **Draw zones**: work zones for stations, walkways for expected transit, and neutral zones for areas to exclude from activity and headcount logic.
3. **Calibrate the floor** if you need distance-aware grouping or trajectory efficiency. Mark the four reference points and enable the transform.
4. **Tune detection**: choose model quality, confidence, idle/motion thresholds, and optional phone detection. Start with a short range.
5. **Configure labels** in the Priority tab. The highest matching label wins; treat the resulting classifications as an advisory, reviewable mapping—not an automatic decision.
6. **Test or add pose rules** only where the footage has enough visual detail. Save the camera configuration as a named preset.
7. **Run and review** the annotated preview, track summary, and events before relying on any aggregate output.
8. **Open the report** and use the exported evidence for a contextual, human-led discussion.

## Observable behaviour states

| State | What the system can observe | Important interpretation note |
| --- | --- | --- |
| `WORKING` | Activity in a marked work zone | Motion is not a measure of work quality or output. |
| `WAITING` | Sustained stillness in a work zone | Could be a machine cycle, measurement, safety procedure, or many other valid tasks. |
| `TRANSIT` | Movement through a walkway or between areas | Expected movement can be configured through zones. |
| `IDLE` | Sustained stillness outside relevant zones | A review cue only; the video does not explain context. |
| `GROUP_INTERACTION` | Several people close together and slow-moving | Requires sensible floor calibration for distance-aware results. |
| `REPEATED_MOVEMENT` | A long, inefficient off-zone path | A trajectory pattern, not proof of an issue. |
| `POSSIBLE_PHONE_INTERACTION` | A phone-like detection sustained on a foreground crop | Experimental; always verify visually. |
| `UNKNOWN` | No reliable conclusion | Kept distinct so uncertainty is not silently converted into a verdict. |

## Outputs

Every analysis creates a timestamped folder under `output/`. Depending on the selected options, it contains:

| File | Purpose |
| --- | --- |
| `report.html` | Interactive, self-contained activity report with visual evidence and filtering. |
| `annotated.mp4` or `annotated.webm` | Original footage with zones, temporary track IDs, and current activity and safety labels. |
| `stabilized.mp4` or `stabilized.webm` | A smoothed presentation clip when generated by the GUI. |
| `report.xlsx` | Workbook export from the GUI, with the generated tables in one file. |
| `timeline.csv` | Per-second state timeline. |
| `track_summary.csv` | Per-track duration summary. |
| `track_summary_smoothed.csv` | Summary after temporal smoothing. |
| `tracks_detail.csv` | Per-frame reconciled boxes for report rebuilding and detailed review. |
| `events.csv` | Group, repeated-movement, phone, pose, and missing-equipment event spans. |
| `ppe_timeline.csv` | Helmet and vest observation intervals per track when safety checks are enabled. |
| `ppe_summary.csv` | Per-item coverage, worn percentage, person-time, and missing episodes when safety checks are enabled. |
| `scene_timeline.csv` | Optional scene/headcount timeline when scene analysis is enabled. |

## Project layout

```text
src/shopfloor/
  admin.py          Desktop Admin UI (shopfloor-admin)
  pipeline.py       Detection, tracking, classification, and CLI (shopfloor-run)
  report.py         Self-contained HTML report builder
  gui_canvas.py     Interactive zone and floor-marking canvas
  gui_tabs.py       Pose and priority configuration tabs
  gui_worker.py     Background analysis and export worker
  profile.py        Configurable analysis profile and thresholds
  preset.py         Named preset persistence
  geometry.py       Floor transforms and trajectory metrics
  states.py         Behaviour labels and display mapping
docs/screenshots/   README gallery images
models/             Local model weights (ignored by Git)
presets/            Local saved camera presets (ignored by Git)
output/             Generated results (ignored by Git)
```

## Docker

Docker support includes both the GUI and headless runner, with project data mounted from the host. See [DOCKER.md](DOCKER.md) for GPU, X11, build, and run instructions.

```bat
build.bat
docker compose up app
```

## Responsible use and limitations

This project should be operated with appropriate notice, legal review, data-retention controls, access restrictions, and human oversight. In particular:

- **Do not infer intent.** Waiting may be essential work; detected activity is not productivity, effort, or value.
- **Do not identify people.** Track IDs are short-lived analysis IDs and should never be connected to employee records.
- **Review false positives.** Occlusion, small distant people, lighting, camera angle, and crowded scenes can destabilize detection and tracking.
- **Treat phone and pose labels as experimental cues.** They should prompt a visual check, never stand alone as evidence.
- **Validate locally.** Label representative short clips by hand and compare results before using any trend or aggregate in practice.
- **Check licences.** Ultralytics code and weights are offered under AGPL-3.0 or an Enterprise licence; assess suitability before any commercial or closed-source deployment.

## Contributing and development notes

Keep generated files, models, cache data, local video, presets, and output folders out of commits. Documentation and screenshot assets are intentionally versioned so the README remains useful on a fresh clone.

---

<div align="center">
  Built for transparent video review—where the footage and the human context stay in the loop.
</div>
