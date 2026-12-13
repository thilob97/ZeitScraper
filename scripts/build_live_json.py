#!/usr/bin/env python3
"""Build the compact JSON that the live dashboard on elric.dev/zeitscraper/ loads.

Reads every CSV in data/raw/articles, de-duplicates articles by their title hash and
writes live/zeitscraper.json: daily counts, a weekday x hour heatmap, monthly series for
the top categories, keywords and sources, rising keywords, the newest articles and the
health of the scraper itself (how many of the latest runs came back empty).

Standard library only, so the GitHub Action needs no extra install. Runs in a few seconds.
"""
import csv
import glob
import json
import os
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_DIR = os.path.join(ROOT, "data", "raw", "articles")
OUT_DIR = os.path.join(ROOT, "live")
OUT_FILE = os.path.join(OUT_DIR, "zeitscraper.json")

TOP_CATEGORIES = 60
TOP_KEYWORDS = 1500
TOP_SOURCES = 14
LATEST = 60
RISING = 24
# Keywords that sit on (almost) every article and carry no meaning on their own
STOP_KEYWORDS = {"News", "Deutsche Presse-Agentur", "dpa"}
MIN_DAY = 20  # a day with fewer articles than this after the last full day is a straggler
EARLIEST = "2024-03-01"  # the scraper started on 2024-03-10; older "Published" dates are re-posts

csv.field_size_limit(10**7)


def clean_category(raw):
    """'Z+ (abopflichtiger Inhalt);\\n   \\nKriminalität' -> ('Kriminalität', True)."""
    paywalled = "Z+" in raw
    name = raw.split("\n")[-1].strip().strip(";").strip()
    return (name or "Ohne Rubrik"), paywalled


def clean_source(raw):
    s = " ".join(raw.split())
    return s or "ohne Angabe"


def read_all():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "article_*.csv")))
    runs = []  # (scrape date, rows) per file
    articles = {}
    total_rows = 0
    for path in files:
        rows = 0
        with open(path, encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.reader(fh, delimiter=";")
            next(reader, None)
            for row in reader:
                if len(row) != 11 or not row[0]:
                    continue
                rows += 1
                articles[row[0]] = row  # later snapshot wins, like scripts/consolidate.py
        total_rows += rows
        name = os.path.basename(path)
        runs.append((f"{name[8:12]}-{name[12:14]}-{name[14:16]}", rows))
    return runs, articles, total_rows


def month_range(first, last):
    y, m = int(first[:4]), int(first[5:7])
    out = []
    while f"{y:04d}-{m:02d}" <= last:
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def main():
    runs, articles, total_rows = read_all()

    recs = []
    for h, title, link, _desc, cat, kws, pub, _upd, _author, source, paywall in articles.values():
        if len(pub) < 13 or pub[:10] < EARLIEST:
            continue
        category, z = clean_category(cat)
        keywords = sorted({k.strip() for k in kws.split(",") if k.strip() and k.strip() not in STOP_KEYWORDS})
        recs.append({
            "d": pub[:10],
            "h": int(pub[11:13]) if pub[11:13].isdigit() else 0,
            "pub": pub,
            "t": title.strip(),
            "l": link.strip(),
            "c": category,
            "k": keywords,
            "s": clean_source(source),
            "z": z or paywall.strip() == "true",
        })
    recs.sort(key=lambda r: r["pub"])

    # A broken run can still pick up one or two stray articles weeks later. They would make the
    # data look current and leave the "rising" window almost empty, so the series ends on the
    # last day that has a real volume of articles.
    per_day = Counter(r["d"] for r in recs)
    last_day = max(d for d, n in per_day.items() if n >= MIN_DAY)
    stragglers = sum(1 for r in recs if r["d"] > last_day)
    recs = [r for r in recs if r["d"] <= last_day]
    first_day = recs[0]["d"]
    months = month_range(first_day[:7], last_day[:7])
    mi = {m: i for i, m in enumerate(months)}

    # ---- days ----
    d0 = date.fromisoformat(first_day)
    n_days = (date.fromisoformat(last_day) - d0).days + 1
    day_n = [0] * n_days
    day_z = [0] * n_days
    # per month: 7 x 24 cells flattened (Monday = 0, hours as published, i.e. Europe/Berlin)
    heat = [[0] * 168 for _ in months]
    for r in recs:
        dd = date.fromisoformat(r["d"])
        i = (dd - d0).days
        day_n[i] += 1
        day_z[i] += r["z"]
        heat[mi[r["d"][:7]]][dd.weekday() * 24 + min(23, r["h"])] += 1

    # ---- monthly series ----
    def monthly(key_fn, top):
        totals = Counter()
        per = defaultdict(lambda: [0] * len(months))
        for r in recs:
            m = mi[r["d"][:7]]
            for key in key_fn(r):
                totals[key] += 1
                per[key][m] += 1
        names = [k for k, _ in totals.most_common(top)]
        return {"names": names, "total": [totals[k] for k in names], "m": [per[k] for k in names]}

    categories = monthly(lambda r: [r["c"]], TOP_CATEGORIES)
    keywords = monthly(lambda r: r["k"], TOP_KEYWORDS)
    sources = monthly(lambda r: [r["s"]], TOP_SOURCES)
    paywall_m = [0] * len(months)
    all_m = [0] * len(months)
    for r in recs:
        m = mi[r["d"][:7]]
        all_m[m] += 1
        paywall_m[m] += r["z"]

    # ---- rising keywords: last 28 days against the 84 days before ----
    ref = date.fromisoformat(last_day)
    recent_from = (ref - timedelta(days=27)).isoformat()
    base_from = (ref - timedelta(days=27 + 84)).isoformat()
    recent, base = Counter(), Counter()
    for r in recs:
        if r["d"] >= recent_from:
            recent.update(r["k"])
        elif r["d"] >= base_from:
            base.update(r["k"])
    rising = []
    for k, n in recent.items():
        if n < 12:
            continue
        before = base[k] / 3  # per 28 days
        rising.append((round(n / (before + 3), 2), k, n, round(before, 1)))
    rising.sort(reverse=True)
    rising = [{"k": k, "n": n, "before": b, "x": x} for x, k, n, b in rising[:RISING]]

    # ---- newest articles ----
    latest = [
        {"t": r["t"], "l": r["l"], "c": r["c"], "p": r["pub"], "z": r["z"], "s": r["s"]}
        for r in reversed(recs[-LATEST:])
    ]

    # ---- scraper health ----
    empty_streak = 0
    for _, rows in reversed(runs):
        if rows:
            break
        empty_streak += 1
    last_ok = next((d for d, rows in reversed(runs) if rows), None)
    last_good = next((d for d, rows in reversed(runs) if rows >= 100), None)
    runs_tail = [[d, rows] for d, rows in runs[-90:]]

    out = {
        "v": 1,
        "generated": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "status": {
            "runs": len(runs),
            "last_run": runs[-1][0] if runs else None,
            "last_run_rows": runs[-1][1] if runs else 0,
            "last_ok_run": last_ok,
            "last_good_run": last_good,
            "stragglers": stragglers,
            "empty_streak": empty_streak,
            "runs_tail": runs_tail,
            "rows_total": total_rows,
            "unique": len(articles),
        },
        "range": {"first": first_day, "last": last_day, "articles": len(recs)},
        "days": {"start": first_day, "n": day_n, "z": day_z},
        "months": months,
        "month_all": all_m,
        "month_z": paywall_m,
        "heat": heat,
        "categories": categories,
        "keywords": keywords,
        "sources": sources,
        "rising": {"from": recent_from, "to": last_day, "items": rising},
        "latest": latest,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(recs)} articles, {len(months)} months, empty streak {empty_streak} -> {os.path.relpath(OUT_FILE, ROOT)} "
          f"({os.path.getsize(OUT_FILE) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
