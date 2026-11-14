"""Allow ``python -m street_fighter_ii`` as well as the console script."""

from __future__ import annotations

import sys

from street_fighter_ii import main

if __name__ == "__main__":
    sys.exit(main())
