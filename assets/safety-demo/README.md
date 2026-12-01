# Shop-floor safety demo

This recording shows helmet and high-visibility vest observations alongside work zones, person tracking, pose rules, activity states, and headcount. At **1:04:40**, one worker has a bare head and a helmet on the workbench while a nearby worker is wearing his hard hat.

![Stabilized shop-floor frame with helmet and vest evidence boxes](screenshots/annotated-safety.jpg)

## Open the demo

| Asset | What it shows |
| --- | --- |
| [Interactive sample report](sample/report.html) | Five seconds of the original camera recording with two video views, the safety timeline, episode filters, and activity metrics. |
| [Annotated evidence PDF](annotated-evidence.pdf) | Numbered arrows and captions explain the screenshots and confirmed equipment observations. |
| [Safety close-up](videos/safety-closeup.mp4) | Cropped view of the bare head, worn helmet, and torsos, with an equipment legend and the sample coverage figures. |
| [End-to-end walkthrough](videos/end-to-end-walkthrough.mp4) | Camera setup, live analysis, and report exploration in one chaptered MP4 with the render wait shortened. |
| [Desktop walkthrough](videos/software-walkthrough.mp4) | Loads the preset, shows zones, PPE settings, pose rules, and activity priority, then runs analysis and opens the Safety results tab. |
| [Report walkthrough](videos/report-walkthrough.mp4) | Filters missing helmets, seeks to video evidence, switches video views, and explores headcount and activity. |
| [Sample metrics](sample/ppe_summary.csv) · [Sample timeline](sample/ppe_timeline.csv) · [Workbook](sample/report.xlsx) | Coverage, worn and missing person-time, and the underlying track intervals and events. |

Open the report locally after keeping the adjacent video files in the same folder. The page uses relative video links and plays without a server.

## Full recording

The complete run covers **1:12:20** of source footage. Analysis uses every third source frame at 6 fps. The stabilized review video preserves all 78,119 source frames at 18 fps, with track boxes interpolated between analysis observations. Its staffing banner uses the same median-smoothed headcount for the displayed number and status.

| Asset | What it shows |
| --- | --- |
| [Full interactive report](runs/full/report.html) | Safety and activity timelines for the full recording, with episode filters and links into both video renders. |
| [Stabilized video](runs/full/stabilized.mp4) · [Annotated video](runs/full/annotated.mp4) | The full camera recording with equipment and activity overlays. |
| [Full workbook](runs/full/report.xlsx) · [PPE summary](runs/full/ppe_summary.csv) · [PPE intervals](runs/full/ppe_timeline.csv) | Exported metrics and observations for the entire run. |
| [Run settings](runs/full/run_profile.json) | Model, camera zones, floor calibration, pose rules, and thresholds used for this run. |
| [Full report walkthrough](videos/full-report-walkthrough.mp4) | Opens the full report and navigates between a missing-helmet episode, the raw and stabilized renders, staffing, and activity. |

| Highlight | Focus |
| --- | --- |
| [Helmet evidence](videos/helmet-review.mp4) | Review a helmet observation against its head-level marking and the scene context. |
| [Safety with activity](videos/safety-and-activity.mp4) | See worn, missing, and unverified equipment while the activity detector continues to label tracks. |
| [Busy-floor tracking](videos/busy-floor-tracking.mp4) | Follow person IDs and pose overlays around marked work zones. |
| [Staffing transition](videos/staffing-transition.mp4) | Watch the scene banner change with the tracked headcount. |
| [Group activity](videos/activity-group.mp4) · [Pose-rule cue](videos/activity-pose-cue.mp4) | Review a group event and a possible phone cue in context. |

| Equipment | Coverage | Missing episodes | Tracks flagged |
| --- | ---: | ---: | ---: |
| Helmet | 63.1% | 49 | 9 |
| Vest | 45.9% | 1,216 | 300 |

The counts are model observations tied to temporary tracks. An episode can recur on the same track. In the presentation copy, activity events were reconstructed from the saved smoothed activity timeline and bounded to visible track frames. The equipment intervals come directly from the PPE analysis.

The presentation includes 48 sampled frames with visually confirmed bare heads. [Confirmed helmet examples](helmet-confirmed-examples.csv)

The full renders are kept under `runs/full/` in the local workspace. The short demo and walkthroughs fit in the repository.

Use the presentation renderer to repeat the full run. It needs FFmpeg and the local PPE checkpoint. Supply `--nvenc` to use NVIDIA encoding on a machine that supports it.

```powershell
uv run python docs/render_safety_demo.py tests/input/kul_ch38_20260717150232_20260717161531.mp4 output/full-safety-run --nvenc
```

## Software and report gallery

| Camera setup | Safety results |
| --- | --- |
| [![Camera setup with PPE controls](screenshots/software-safety-settings.jpg)](screenshots/software-safety-settings.jpg) | [![Safety results in the desktop app](screenshots/software-safety-results.jpg)](screenshots/software-safety-results.jpg) |
| [Work zones](screenshots/software-camera-zones.jpg) · [Pose rules](screenshots/software-pose-rules.jpg) · [Activity priority](screenshots/software-activity-priority.jpg) | [Safety dashboard](screenshots/sample-report-safety.jpg) · [Helmet episode filter](screenshots/sample-report-helmet-filter.jpg) · [Mobile report](screenshots/sample-report-mobile.jpg) |

| Headcount and staffing | Activity review |
| --- | --- |
| [![Report headcount and staffing timeline](screenshots/sample-report-headcount.jpg)](screenshots/sample-report-headcount.jpg) | [![Report by-person activity review](screenshots/sample-report-person.jpg)](screenshots/sample-report-person.jpg) |
| [Report overview](screenshots/sample-report-overview.jpg) | [Activity by time](screenshots/sample-report-activity-timeline.jpg) |

[![Helmet observations at four source timestamps](screenshots/full-safety-across-recording.jpg)](screenshots/full-safety-across-recording.jpg)

| Full safety timeline | Reviewable helmet evidence |
| --- | --- |
| [![Full report showing per-equipment metrics and safety timelines](screenshots/full-report-safety.jpg)](screenshots/full-report-safety.jpg) | [![Helmet evidence clip with its coverage metrics](screenshots/helmet-review.jpg)](screenshots/helmet-review.jpg) |
| [Filtered episodes](screenshots/full-report-helmet-filter.jpg) · [Headcount timeline](screenshots/full-report-headcount.jpg) · [Mobile layout](screenshots/full-report-mobile.jpg) | [Group activity](screenshots/activity-group.jpg) · [Pose-rule cue](screenshots/activity-pose-cue.jpg) · [Staffing transition](screenshots/staffing-transition.jpg) |

## Camera calibration

The `demo-lite` and `kul_ch38` presets use the same four equipment confidence thresholds and require repeated observations before reporting worn or missing gear. Red marks show the detected location of missing gear, green marks show visible gear, and unverified observations carry a gray badge. The vest-present threshold is higher because several ordinary shirts in this footage were proposed as vests at lower confidence.

The [spot-check labels](calibration-review.csv) cover **108 equipment observations across 19 source timestamps**. They compare single-frame model output with manual review. Temporal confirmation and tracker coverage can affect the results in a video run.

| Visually reviewed gear | Matched | Unverified |
| --- | ---: | ---: |
| Hard hat worn | 46 | 4 |
| Helmet missing | 3 | 1 |
| Safety vest missing | 38 | 16 |

The spot check had four bare-head examples and no clearly worn high-visibility vest examples. A longer person crop recovered one additional bare head in the comparison. The report includes coverage so the worn percentage can be read in context.
