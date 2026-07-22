# Running in Docker (GPU + GUI)

The image ships the full app — the PySide6 Admin GUI **and** the headless CLI —
on a CUDA 12.6 base matching `torch 2.9.1+cu126`. All data folders
(`models/`, `output/`, `presets/`, `profiles/`, `data/`, `.cache/`, `videos/`)
are **bind-mounted from beside `docker-compose.yml`**, so the container shares
your weights, inputs and results. Nothing data-like is baked into the image.

## Prerequisites

- **NVIDIA GPU + driver** on the host, and the **NVIDIA Container Toolkit**
  (so `--gpus all` / the compose `nvidia` device works).
- **Docker Desktop** (Windows/macOS) or Docker Engine (Linux).
- **An X server** for the GUI:
  - **Windows:** install [VcXsrv](https://sourceforge.net/projects/vcxsrv/),
    launch **XLaunch** → *Multiple windows* → *Start no client* →
    **check "Disable access control"**.
  - **Linux:** run `xhost +local:docker` and uncomment the `/tmp/.X11-unix`
    mount in `docker-compose.yml`.

## First-time setup

```bat
set DOCKER_USER=yourdockerhubname
mkdir videos            REM put source clips here; they appear at /videos in the container
```

The `models/` folder already holds your `.pt` weights; they're mounted in, so
the container uses them directly (and any auto-download lands back in `models/`).

## Build

```bat
build.bat            REM  yourname/shopfloor-activity:latest
build.bat v0.1.0     REM  a versioned tag (also updates :latest)
```

## Run the GUI

```bat
docker compose up app
```

On Windows the compose file defaults `DISPLAY=host.docker.internal:0.0`, which
reaches VcXsrv. The Admin window opens on your desktop; mark zones, save presets,
run analysis — outputs land in `output/` on the host.

## Run headless (no GUI, no X server needed)

```bat
docker compose run --rm app run /videos/clip.mp4 --preset myzone
docker compose run --rm app run /videos/clip.mp4 --no-video
```

`run` forwards to the CLI (`main.py run`), which writes the report, CSVs and the
annotated / stabilized clips into `output/`.

## Push to Docker Hub (public)

```bat
docker login
push.bat            REM  pushes :latest
push.bat v0.1.0     REM  pushes :v0.1.0 and :latest
```

## Verify GPU inside the container

```bat
docker compose run --rm app -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

(That overrides the entrypoint; it should print `True` and your GPU name.)

## Notes / gotchas

- **GUI is Qt over X11.** If the window doesn't appear: confirm VcXsrv is running
  with access control disabled, and that `DISPLAY` matches. `QT_QPA_PLATFORM=xcb`
  and `QT_X11_NO_MITSHM=1` are already set in the image.
- **OpenCV is the headless build** in the image (`opencv-python-headless`) so its
  bundled Qt doesn't fight PySide6's. Video encoding still works; the codec
  fallback (H.264 → VP8/VP9 webm → mp4v) picks a browser-playable clip.
- **Weights aren't in the image** on purpose — they're large and license-bound.
  Keep them in `models/`; they're mounted at `/app/models`.
