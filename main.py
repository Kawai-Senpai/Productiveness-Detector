"""Root launcher for the shop-floor activity estimator.

Run straight from the repo without installing the package:

    python main.py            # open the Admin GUI (default)
    python main.py admin      # open the Admin GUI
    python main.py run ...     # run the CLI pipeline (pass its args through)

`run` forwards every remaining argument to the pipeline, e.g.:

    python main.py run --help
    python main.py run video.mp4 --profile profiles/foo.json
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make `import shopfloor...` work when running from a checkout (src/ layout),
# whether or not the package has been pip/uv-installed.
SRC = Path(__file__).resolve().parent / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> None:
    args = sys.argv[1:]
    command = args[0].lower() if args else "admin"

    if command in ("admin", "gui"):
        from shopfloor.admin import main as admin_main
        admin_main()
    elif command == "run":
        # Hand the remaining args to the pipeline's argparse as if invoked directly.
        sys.argv = [sys.argv[0], *args[1:]]
        from shopfloor.pipeline import main as pipeline_main
        pipeline_main()
    elif command in ("-h", "--help", "help"):
        print(__doc__)
    else:
        print(f"Unknown command: {command!r}\n")
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
