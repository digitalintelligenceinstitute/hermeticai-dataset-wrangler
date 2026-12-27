"""The data that comes with the program."""

from __future__ import annotations

from pathlib import Path

#: A small made-up survey with the usual faults, to try things out on.
SAMPLE_SURVEY = Path(__file__).resolve().parents[1] / "samples" / "customer_survey.csv"
