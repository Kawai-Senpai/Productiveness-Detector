# Technology stack

This project analyses a **fixed-camera shop-floor video**. It detects people,
keeps the same temporary ID as they move, and creates an activity report. It
reports observable activity; it is not a measure of employee productivity.

## At a glance

| What it does | Technology / method | Where it is used |
| --- | --- | --- |
| Main language | Python 3.10+ | Whole project |
| Desktop app | PySide6 (Qt) | `src/shopfloor/admin.py`, `gui_canvas.py`, `gui_tabs.py` |
| Reads and draws video | OpenCV | `src/shopfloor/pipeline.py`, GUI, reports |
| Finds people | Ultralytics YOLO | `Pipeline._load_models()` and detection methods in `pipeline.py` |
| Keeps IDs between frames | ByteTrack | `Pipeline._track_tiled()` in `pipeline.py` |
| Finds body joints | YOLO pose model | `Pipeline._pose_pass()` and `keypoints.py` |
| Groups nearby people | DBSCAN from scikit-learn | `Pipeline._grouped_ids()` |
| Works with tables | pandas | Pipeline outputs, reports, and exports |
| Creates Excel files | openpyxl | `src/shopfloor/gui_worker.py` |
| Packages/runs the app | `uv` + Hatchling | `pyproject.toml` |

## How the video analysis works

1. **Open a video** — OpenCV reads one frame at a time.
2. **Detect people** — YOLO draws a rectangle around every detected person.
3. **Track people** — ByteTrack compares detections in nearby frames and gives
   each person a temporary ID, such as `T17`.
4. **Measure movement** — The app compares each person's current and previous
   position. It also measures pixel changes inside their box.
5. **Check zones** — The configured work-zone polygons tell the app whether a
   tracked person is inside a work area.
6. **Optionally estimate pose** — The pose model returns 17 body keypoints,
   such as shoulders, elbows, hips, knees, and ankles. Configurable rules can
   use these points to identify visible poses.
7. **Reconcile short ID breaks** — If a person disappears briefly and receives
   a new ByteTrack ID, the app can conservatively join the fragments when their
   time gap, foot-point location, box size, and torso colour are similar.
8. **Export evidence** — The app writes an annotated video, CSV files, an HTML
   report, and optionally an Excel workbook.

## Important methods in plain language

### YOLO person detection

YOLO is the model that looks at a frame and answers: “Where are the people?”
It returns a bounding box and a confidence score for each detection. The
project can use tiled detection for far-away people: it splits a frame into
overlapping smaller views, detects people in each view, then removes duplicate
boxes with non-maximum suppression (NMS).

### ByteTrack identity tracking

ByteTrack does not identify a real person by name. It links nearby person boxes
across consecutive frames so the app can say “this is probably the same visible
person as a moment ago.” IDs are temporary and local to a run.

### Pose keypoints

The pose model places points on visible body joints. This supports visual pose
rules; it does not infer intent, performance, or personal characteristics.

### Perspective transform

When floor calibration is enabled, OpenCV maps image coordinates onto a simple
floor plane. This makes distance and grouping rules less affected by how far a
person is from the camera. The code lives in `src/shopfloor/geometry.py`.

### DBSCAN grouping

DBSCAN is a clustering method. Here it groups people who are close together on
the calibrated floor plane, without needing the number of groups in advance.

## Main project folders

| Folder | Purpose |
| --- | --- |
| `src/shopfloor/` | Application source code |
| `models/` | Local YOLO model weights |
| `presets/` | Saved zones, rules, and analysis settings |
| `tests/input/` | Sample input videos |
| `output/` | Generated reports and annotated videos |
| `docs/` | Documentation and technical images |

## Useful entry points

- `shopfloor-admin` starts the desktop application.
- `shopfloor-run <video>` runs analysis from the command line.
- `src/shopfloor/pipeline.py` contains the core analysis flow.

The project has these main categories of detections:

1. **Person Detection**
   - Detects people in each video frame.
   - Uses YOLO bounding boxes and confidence scores.

2. **Person Tracking**
   - Assigns temporary IDs such as `T17`.
   - Tracks the same visible person across multiple frames using ByteTrack.

3. **Zone-Based Activity Detection**
   - **WORKING** – movement detected inside a work zone.
   - **WAITING** – a person remains still inside a work zone.
   - **TRANSIT** – movement through a walkway or between areas.
   - **IDLE** – sustained stillness outside relevant zones.

4. **Interaction Detection**
   - **GROUP_INTERACTION** – multiple people are close together and moving slowly.

5. **Movement Pattern Detection**
   - **REPEATED_MOVEMENT** – repeated or inefficient movement outside expected areas.

6. **Phone-Related Detection**
   - **POSSIBLE_PHONE_INTERACTION** – detects a possible phone-like object or interaction.
   - This is experimental and must be verified visually.

7. **Pose Detection**
   - Detects body keypoints such as shoulders, elbows, hips, knees, and ankles.
   - Supports configurable pose rules.

8. **Scene-Level Detection**
   - Counts people in the scene.
   - Tracks scene coverage and overall activity over time.

9. **Unknown State**
   - **UNKNOWN** – used when the system cannot confidently classify the person’s activity.