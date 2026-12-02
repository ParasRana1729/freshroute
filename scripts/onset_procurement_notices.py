"""Emit state/crop keys where a prospective Rabi purchase announcement was public by day-end.

This indicator tracks an announcement, not the operation of a buying centre,
realized purchases, a purchase guarantee, or a forecast quantity.
"""

import argparse
from datetime import date, timedelta
import json
from pathlib import Path

GRAM = "BENGAL GRAM(GRAM)(WHOLE)"
LENTIL = "LENTIL(MASUR)(WHOLE)"

# All times local (IST). Put a state/crop on the list only after a public source.
# Dates are feature days: the forecast is issued after that day's market close.
NOTICES = [
    (
        "2026-02-24",
        "21:34",
        "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2232452",
        {
            "MAHARASHTRA": [GRAM],
            "GUJARAT": [GRAM, "MUSTARD"],
            "MADHYA PRADESH": [GRAM, LENTIL],
            "RAJASTHAN": [GRAM, "MUSTARD"],
        },
    ),
    # The March 23 cabinet document described a March 25 policy start. The
    # March 29 evening broadcast then announced operational opening on March 30.
    # Conservatively activate on the latter public notice for this experiment.
    (
        "2026-03-29",
        "19:20",
        "https://www.newsonair.gov.in/wp-content/uploads/2026/03/hindi-luc-1920.pdf",
        {"UTTAR PRADESH": ["WHEAT"]},
    ),
    (
        "2026-03-30",
        "21:24",
        "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2247112",
        {
            "HARYANA": [GRAM, "MUSTARD"],
            "UTTAR PRADESH": [GRAM, LENTIL, "MUSTARD"],
            "KARNATAKA": ["SAFFLOWER"],
        },
    ),
    (
        "2026-03-31",
        "11:10",
        "https://newsonair.gov.in/punjab-to-procure-132-lmt-wheat-against-the-target-of-122-lmt-during-procurement-season/",
        {"PUNJAB": ["WHEAT"]},
    ),
    (
        "2026-04-22",
        "19:59",
        "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2254655",
        {
            "ODISHA": [
                "GREEN GRAM(MOONG)(WHOLE)",
                "BLACK GRAM(URD BEANS)(WHOLE)",
                "GROUNDNUT",
                "SUNFLOWER/SUNFLOWER SEED",
                "MUSTARD",
            ]
        },
    ),
]


def events(end):
    keys = set()
    for issued, _, _, mapping in NOTICES:
        day = date.fromisoformat(issued)
        while day <= end:
            for state, crops in mapping.items():
                keys.update((day.isoformat(), state, c) for c in crops)
            day += timedelta(days=1)
    return [dict(date=d, state_name=s, commodity_name=c) for d, s, c in sorted(keys)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(events(date(2026, 4, 29)), indent=2) + "\n")
