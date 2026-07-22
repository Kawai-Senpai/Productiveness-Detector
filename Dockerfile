# Shop-floor activity estimator — GPU image with the PySide6 GUI.
#
# Base: CUDA 12.6 runtime + cuDNN on Ubuntu 22.04, matching the project's
# torch 2.9.1+cu126. The GUI is a Qt (PySide6) desktop app, so the container
# forwards X11 to a display on the host (VcXsrv on Windows, the X socket on
# Linux) — see docker-compose.yml and DOCKER.md.
#
# Model weights, videos, outputs, presets and caches are NOT baked in; they are
# bind-mounted from beside docker-compose.yml so the image stays small and the
# same image works for everyone.

FROM nvidia/cuda:12.6.2-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # Qt: use the X11 platform plugin and don't try shared-memory with the host.
    QT_X11_NO_MITSHM=1 \
    QT_QPA_PLATFORM=xcb

# --- system deps -----------------------------------------------------------
# python + the native libraries Qt/xcb and OpenCV need at runtime. Without the
# xcb/xkb/GL libs PySide6 aborts with "could not load the Qt platform plugin".
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev \
        ffmpeg \
        libgl1 libglib2.0-0 \
        libsm6 libxext6 libxrender1 \
        libxcb1 libxcb-cursor0 libxcb-icccm4 libxcb-image0 \
        libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 \
        libxcb-shape0 libxcb-xinerama0 libxcb-xfixes0 libxcb-util1 \
        libxkbcommon-x11-0 libdbus-1-3 libegl1 libopengl0 \
        fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/bin/python

# --- python deps -----------------------------------------------------------
# Install the CUDA 12.6 torch wheel FIRST from the cu126 index so ultralytics
# does not pull a CPU-only torch on top of it. Then the app deps (torch is
# already satisfied, so this resolves without touching it).
RUN python -m pip install --upgrade pip && \
    python -m pip install \
        --index-url https://download.pytorch.org/whl/cu126 \
        torch==2.9.1 torchvision

# opencv-python ships its own Qt and clashes with PySide6's inside one process;
# the headless build has no such conflict, so use it for OpenCV's own bits.
RUN python -m pip install \
        "ultralytics>=8.3.0" \
        "lap>=0.5.12" \
        "supervision>=0.24.0" \
        "opencv-python-headless>=4.9.0" \
        "numpy>=1.26.0" \
        "pandas>=2.1.0" \
        "scikit-learn>=1.4.0" \
        "PySide6>=6.6.0" \
        "openpyxl>=3.1.0"

# --- app -------------------------------------------------------------------
WORKDIR /app
# Only the code — everything data-like is bind-mounted at runtime.
COPY src/ ./src/
COPY main.py ./main.py
COPY README.md ./README.md
COPY pyproject.toml ./pyproject.toml

ENV PYTHONPATH=/app/src

# Default: open the Admin GUI (needs X11 forwarding). Override the command to
# run headless, e.g.  docker compose run --rm app run /videos/clip.mp4
ENTRYPOINT ["python", "main.py"]
CMD ["admin"]
