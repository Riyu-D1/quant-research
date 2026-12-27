"""Keep Chart Agent Lab unit tests off the live Autopilot background runner."""
from __future__ import annotations

import os

os.environ.setdefault("CHART_LAB_DISABLE_AUTOPILOT_RUNNER", "1")
os.environ.setdefault("CHART_LAB_OFFLINE_REGIME", "1")
