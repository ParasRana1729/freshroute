"""Inventory original IMD releases for an as-of harvest-advisory feasibility check."""

import argparse
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import requests
from scripts.onset_issued_weather import IST
from email.utils import parsedate_to_datetime


def check(day, cache):
    path = cache / (str(day) + ".json")
    if path.exists():
        return json.loads(path.read_text())
    stamp = day.strftime("%d-%m-%Y")
    url = (
        f"https://mausam.imd.gov.in/Forecast/marquee_data/Press%20Release%20{stamp}.pdf"
    )
    alternate = {
        date(2026, 3, 4): "https://mausam.imd.gov.in/Forecast/marquee_data/Press%20Release%2004-03-2026%20%281%29.pdf",
        date(2026, 3, 20): "https://internal.imd.gov.in/press_release/20260320_pr_4825.pdf",
    }
    url = alternate.get(day, url)
    row = {"date": str(day), "url": url}
    try:
        response = requests.get(url, timeout=15)
        row["status"] = response.status_code
        if response.status_code != 200 or not response.content.startswith(b"%PDF"):
            return row
        row["sha256"] = hashlib.sha256(response.content).hexdigest()
        header = response.headers.get("Last-Modified")
        row["last_modified"] = header
        if header is None:
            return row
        published = parsedate_to_datetime(header).astimezone(IST)
        row["same_day_server_timestamp"] = published.date() == day
        text = subprocess.run(
            ["pdftotext", "-layout", "-", "-"],
            input=response.content,
            capture_output=True,
            check=True,
        ).stdout.decode("utf-8")
        (cache / (str(day) + ".txt")).write_text(text)
        first = text.split("\f", 1)[0]
        row["issue_header"] = [
            s.strip()
            for s in first.splitlines()
            if re.search(r"(Date|Time)\s*of\s*Issue", s, re.I)
        ][:3]
        # Vocabulary screen only. Explicit crop/region/action/validity coding
        # and distinguishing past harvests from new instructions require review.
        row["mentions_harvest"] = bool(
            re.search(r"\bharvest(?:ing|ed|s)?\b", text, re.I)
        )
    except (
        requests.RequestException,
        ValueError,
        subprocess.CalledProcessError,
    ) as error:
        row["error"] = type(error).__name__
    if "sha256" in row and "error" not in row:
        path.write_text(json.dumps(row))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    start, end = date(2026, 2, 1), date(2026, 4, 29)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(
            pool.map(
                lambda day: check(day, args.cache),
                [start + timedelta(days=i) for i in range((end - start).days + 1)],
            )
        )
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
