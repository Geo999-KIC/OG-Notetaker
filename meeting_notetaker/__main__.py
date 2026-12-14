"""Allow running via `python -m meeting_notetaker`."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
