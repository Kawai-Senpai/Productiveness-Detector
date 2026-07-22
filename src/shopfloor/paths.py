"""Project paths and cache redirection.

Import this module *before* importing ultralytics/torch anywhere. It forces
every framework cache into the project tree so nothing lands in
``C:\\Users\\...\\AppData`` or the Windows temp directory:

  - Ultralytics settings / datasets / weights  -> ``.cache/ultralytics``
  - Torch hub + torch home                      -> ``.cache/torch``
  - Matplotlib config (pulled in by ultralytics) -> ``.cache/matplotlib``

Model weights we manage explicitly live in ``models/``.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

# Project root = two levels up from this file (src/shopfloor/paths.py).
ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"
PRESETS_DIR = ROOT / "presets"     # named, global settings bundles
DATA_DIR = ROOT / "data"           # app storage (app_state.json, sqlite etc.)
# The repository's bundled sample clips live in ``tests/input``.  Keep this
# explicit (rather than relying on the process working directory) so the GUI
# opens in the right place from an installed entry point too.
INPUTS_DIR = ROOT / "tests" / "input"
CACHE_DIR = ROOT / ".cache"

_ULTRA_DIR = CACHE_DIR / "ultralytics"
_TORCH_DIR = CACHE_DIR / "torch"
_MPL_DIR = CACHE_DIR / "matplotlib"


def _ensure_dirs() -> None:
    for d in (
        MODELS_DIR,
        OUTPUT_DIR,
        PRESETS_DIR,
        DATA_DIR,
        CACHE_DIR,
        _ULTRA_DIR,
        _TORCH_DIR,
        _MPL_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def configure_caches() -> None:
    """Point all framework caches at the project. Idempotent; call early."""
    _ensure_dirs()

    # Ultralytics: config dir (settings.json, trackers), and don't auto-update.
    os.environ.setdefault("YOLO_CONFIG_DIR", str(_ULTRA_DIR))
    os.environ.setdefault("ULTRALYTICS_DIR", str(_ULTRA_DIR))

    # Torch: weights hub + general torch home.
    os.environ.setdefault("TORCH_HOME", str(_TORCH_DIR))
    os.environ.setdefault("TORCH_HUB", str(_TORCH_DIR / "hub"))

    # Matplotlib config (ultralytics imports it).
    os.environ.setdefault("MPLCONFIGDIR", str(_MPL_DIR))

    # Keep HF/other caches local too, in case a dependency reaches for them.
    os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
    os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))


def model_path(name: str) -> Path:
    """Absolute path to a weights file inside ``models/``.

    Downloads the weights there on first use. Ultralytics would otherwise
    fetch missing weights into the current working directory, scattering
    .pt files wherever the app happened to be launched from."""
    dest = MODELS_DIR / name
    if dest.exists():
        return dest
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from ultralytics.utils.downloads import attempt_download_asset
        # Downloads to CWD, so run it from models/ and keep the file there.
        cwd = os.getcwd()
        try:
            os.chdir(MODELS_DIR)
            got = Path(attempt_download_asset(name)).resolve()
        finally:
            os.chdir(cwd)
        if got.exists() and got != dest:
            shutil.move(str(got), str(dest))
    except Exception:
        # Leave it to the caller/ultralytics; a clear load error is better
        # than masking the real cause here.
        pass
    return dest


# Configure on import so callers only need `import shopfloor.paths`.
configure_caches()
