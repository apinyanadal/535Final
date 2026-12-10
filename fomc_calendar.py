"""
Scheduled FOMC decision days from the Federal Reserve's own calendar pages.

Writes data/fomc_dates.csv (one row per scheduled meeting, decision day = last day of the meeting).
Only scheduled meetings are kept: they are published about a year ahead, so using them in a filter
is not look-ahead. Unscheduled conference calls (for example March 2020) are left out on purpose.

Run: python fomc_calendar.py
"""
import re
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "fomc_dates.csv"
BASE = "https://www.federalreserve.gov/monetarypolicy"
HEADERS = {"User-Agent": "Mozilla/5.0 (535Final research)"}
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                                       "august", "september", "october", "november", "december"], 1)}
ABBR = {m[:3]: i for m, i in MONTHS.items()}


def _month(tok):
    t = tok.strip().lower()
    return MONTHS.get(t) or ABBR.get(t[:3])


def _text(html):
    t = re.sub(r"<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", t)


MEET = re.compile(r"\b([A-Z][a-z]+)(?:/([A-Z][a-z]+))?\s+(\d{1,2})(?:-(\d{1,2}))?\*?(?=\s)")


def parse_block(text, year):
    """Decision days in a block of text for one year. 'April/May 30-1' resolves to May 1."""
    out = []
    for m in MEET.finditer(text):
        m1, m2, d1 = m.group(1), m.group(2), int(m.group(3))
        d2 = int(m.group(4)) if m.group(4) else d1
        mo1 = _month(m1)
        if not mo1:
            continue
        if re.match(r"\s*\((notation|unscheduled)", text[m.end():m.end() + 20], re.I):
            continue  # not a scheduled decision meeting
        mo = _month(m2) if m2 else (mo1 if d2 >= d1 else mo1 + 1)
        if not mo:
            continue
        try:
            out.append(pd.Timestamp(year=year, month=mo, day=d2))
        except ValueError:
            continue
    return out


def current_calendar():
    html = requests.get(f"{BASE}/fomccalendars.htm", headers=HEADERS, timeout=60).text
    text = _text(html)
    heads = list(re.finditer(r"(\d{4}) FOMC Meetings", text))
    days = []
    for k, h in enumerate(heads):
        seg = text[h.end(): heads[k + 1].start() if k + 1 < len(heads) else len(text)]
        days += parse_block(seg, int(h.group(1)))
    return days


def historical(year):
    html = requests.get(f"{BASE}/fomchistorical{year}.htm", headers=HEADERS, timeout=60).text
    text = _text(html)
    # Scheduled meetings are written "January 27-28 Meeting - 2015"; calls say "Conference Call"
    days = []
    for m in re.finditer(r"([A-Z][a-z]+(?:/[A-Z][a-z]+)?\s+\d{1,2}(?:-\d{1,2})?)\s+Meeting\s*-\s*" + str(year), text):
        days += parse_block(m.group(1) + " ", year)
    return days


def build(first_year=2009):
    days = set(current_calendar())
    covered = {d.year for d in days}
    for y in range(first_year, min(covered) if covered else 2027):
        days |= set(historical(y))
    s = pd.Series(sorted(days), name="decision_day")
    return s


def main():
    s = build()
    by_year = s.dt.year.value_counts().sort_index()
    bad = by_year[(by_year < 7) | (by_year > 9)]
    if len(bad):
        print("Unexpected meeting counts:", bad.to_dict())
        sys.exit(1)
    OUT.parent.mkdir(exist_ok=True)
    s.dt.strftime("%Y-%m-%d").to_csv(OUT, index=False)
    print(f"{len(s)} scheduled FOMC decision days, {s.min().date()} to {s.max().date()}")
    print(by_year.to_dict())


if __name__ == "__main__":
    main()
