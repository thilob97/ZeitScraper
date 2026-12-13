#!/usr/bin/env python3
"""Build the compact JSON that the live dashboard on elric.dev/zeitscraper/ loads.

Reads every CSV in data/raw/articles, de-duplicates articles by their link and writes
live/zeitscraper.json: daily counts, a weekday x hour heatmap, monthly series for the top
categories, keywords and sources, rising keywords, the newest articles and the health of the
scraper itself (how many of the latest runs came back empty).

Why the link and not a title hash: dpa often re-titles a story after publication, so a title
hash would count one article several times, and recurring titles such as "Bilder des Tages"
would merge hundreds of different articles into one.

Deeper views: a keyword co-occurrence network with Louvain clusters for each dashboard time
range, the biggest single-day news waves per keyword, the paywall share per category and how
often headlines were rewritten.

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
NET_NODES = 140       # keywords per cluster map
NET_EDGES_PER_NODE = 5
WAVES = 80
# zeit.de section tags that sit on whole departments; on the map they would pull every topic together
NET_STOP = {"Politik", "Gesellschaft", "Kultur", "Wirtschaft", "Sport", "Feuilleton", "Wissen", "Panorama", "Arbeit", "Familie", "Geld"}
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


def article_key(row):
    link = row[2].strip().split("?")[0].split("#")[0].rstrip("/")
    return link or "hash:" + row[0]


def read_all():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "article_*.csv")))
    runs = []  # (scrape date, rows) per file
    articles = {}
    titles = defaultdict(list)  # key -> distinct titles in the order they were seen
    hashes = set()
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
                key = article_key(row)
                articles[key] = row  # later snapshot wins
                hashes.add(row[0])
                t = row[1].strip()
                if t and t not in titles[key]:
                    titles[key].append(t)
        total_rows += rows
        name = os.path.basename(path)
        runs.append((f"{name[8:12]}-{name[12:14]}-{name[14:16]}", rows))
    return runs, articles, titles, len(hashes), total_rows


def month_range(first, last):
    y, m = int(first[:4]), int(first[5:7])
    out = []
    while f"{y:04d}-{m:02d}" <= last:
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def time_windows(months):
    """Same windows as the range presets on the dashboard."""
    last = len(months) - 1
    out = {"all": (0, last), "12m": (max(0, last - 11), last), "3m": (max(0, last - 2), last)}
    for y in sorted({m[:4] for m in months}):
        idx = [i for i, m in enumerate(months) if m.startswith(y)]
        out[y] = (idx[0], idx[-1])
    return out


def louvain(nodes, edges, seed=7):
    """Plain Louvain community detection on a weighted undirected graph (standard library)."""
    import random
    rnd = random.Random(seed)
    graph = {n: defaultdict(float) for n in nodes}
    for a, b, w in edges:
        graph[a][b] += w
        graph[b][a] += w
    part = {n: n for n in nodes}  # original node -> current community
    while True:
        m2 = sum(sum(nb.values()) for nb in graph.values())
        if m2 == 0:
            break
        k = {n: sum(nb.values()) for n, nb in graph.items()}
        comm = {n: n for n in graph}
        tot = dict(k)
        moved_any = False
        improved = True
        while improved:
            improved = False
            order = list(graph)
            rnd.shuffle(order)
            for n in order:
                c0 = comm[n]
                links = defaultdict(float)
                for nb, w in graph[n].items():
                    if nb != n:
                        links[comm[nb]] += w
                tot[c0] -= k[n]
                best, best_gain = c0, links.get(c0, 0.0) - tot[c0] * k[n] / m2
                for c, w in links.items():
                    gain = w - tot[c] * k[n] / m2
                    if gain > best_gain + 1e-12:
                        best, best_gain = c, gain
                tot[best] += k[n]
                if best != c0:
                    comm[n] = best
                    improved = moved_any = True
        if not moved_any:
            break
        part = {n: comm[c] for n, c in part.items()}
        new = defaultdict(lambda: defaultdict(float))
        for a, nb in graph.items():
            new[comm[a]]  # keep communities without links (isolated keywords) in the graph
            for b, w in nb.items():
                new[comm[a]][comm[b]] += w
        graph = new
    ids = {c: i for i, c in enumerate(sorted(set(part.values()), key=str))}
    return {n: ids[c] for n, c in part.items()}


def keyword_network(rs):
    """Keyword co-occurrence map: top keywords, cosine-normalised links, Louvain clusters."""
    freq = Counter(k for r in rs for k in r["k"] if k not in NET_STOP)
    nodes = [k for k, _ in freq.most_common(NET_NODES)]
    if len(nodes) < 10:
        return None
    idx = {k: i for i, k in enumerate(nodes)}
    co = Counter()
    for r in rs:
        ks = sorted(idx[k] for k in r["k"] if k in idx)
        for a in range(len(ks)):
            for b in range(a + 1, len(ks)):
                co[(ks[a], ks[b])] += 1
    min_co = max(4, len(rs) // 40000)
    cand = defaultdict(list)
    for (a, b), c in co.items():
        if c < min_co:
            continue
        w = c / ((freq[nodes[a]] * freq[nodes[b]]) ** 0.5)  # cosine keeps hubs from swallowing the map
        cand[a].append((w, b, c))
        cand[b].append((w, a, c))
    keep = {}
    for a, lst in cand.items():
        for w, b, c in sorted(lst, reverse=True)[:NET_EDGES_PER_NODE]:
            if w >= 0.04:
                keep[(min(a, b), max(a, b))] = (round(w, 4), c)
    comm = louvain(list(range(len(nodes))), [(a, b, w) for (a, b), (w, c) in keep.items()])
    members = defaultdict(list)
    for i, c in comm.items():
        members[c].append(i)
    order = sorted(members, key=lambda c: -sum(freq[nodes[i]] for i in members[c]))
    remap = {c: j for j, c in enumerate(order)}
    clusters = []
    for c in order:
        top = sorted(members[c], key=lambda i: -freq[nodes[i]])
        clusters.append({"name": " · ".join(nodes[i] for i in top[:2]), "size": len(top),
                         "articles": sum(freq[nodes[i]] for i in top)})
    return {
        "n": len(rs),
        "nodes": [[k, freq[k], remap[comm[i]]] for i, k in enumerate(nodes)],
        "edges": [[a, b, w, c] for (a, b), (w, c) in sorted(keep.items())],
        "clusters": clusters,
    }


def news_waves(recs, vocab, first_day):
    """The biggest single-day spike per keyword, measured against its previous four weeks."""
    by_kw = defaultdict(Counter)
    titles_by = defaultdict(list)
    for r in recs:
        for k in r["k"]:
            if k in vocab:
                by_kw[k][r["d"]] += 1
                if len(titles_by[(k, r["d"])]) < 3:
                    titles_by[(k, r["d"])].append([r["t"], r["l"]])
    best = []
    earliest = (date.fromisoformat(first_day) + timedelta(days=28)).isoformat()  # needs four weeks of history
    for k, days in by_kw.items():
        top = None
        for d, n in days.items():
            if n < 20 or d < earliest:
                continue
            dd = date.fromisoformat(d)
            prev = sorted(days.get((dd - timedelta(days=i)).isoformat(), 0) for i in range(1, 29))
            base = (prev[13] + prev[14]) / 2  # median of the 28 days before
            score = n / (base + 2)
            if top is None or score > top[0]:
                top = (score, d, n, base)
        if top and top[0] >= 4:
            best.append((round(top[0], 1), k, top[1], top[2], top[3]))
    best.sort(reverse=True)
    out, per_day = [], Counter()
    for score, k, d, n, base in best:
        if per_day[d] >= 1:  # one big day spikes several related keywords; keep the strongest
            continue
        per_day[d] += 1
        out.append({"k": k, "d": d, "n": n, "base": base, "x": score, "t": titles_by[(k, d)]})
        if len(out) >= WAVES:
            break
    return out


def retitle_stats(recs, months, mi):
    """How often a headline was rewritten after publication (same link, another title later)."""
    per_m = [0] * len(months)
    by_cat = Counter()
    cat_n = Counter()
    changed = []
    for r in recs:
        if "liveblog" in r["l"]:
            continue  # a liveblog keeps its address and changes its title all day long
        cat_n[r["c"]] += 1
        if len(r["tt"]) > 1:
            per_m[mi[r["d"][:7]]] += 1
            by_cat[r["c"]] += 1
            changed.append(r)
    examples = [{"d": r["d"], "c": r["c"], "l": r["l"], "tt": r["tt"][:4]} for r in changed[-40:]][::-1]
    cats = sorted(([c, n, cat_n[c]] for c, n in by_cat.items() if cat_n[c] >= 400), key=lambda x: -x[1] / x[2])[:40]
    return {"m": per_m, "cats": cats, "examples": examples}


def main():
    runs, articles, titles, unique_hashes, total_rows = read_all()

    recs = []
    for key, (h, title, link, _desc, cat, kws, pub, _upd, _author, source, paywall) in articles.items():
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
            "tt": titles[key],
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
    cat_z = defaultdict(lambda: [0] * len(months))
    for r in recs:
        if r["z"]:
            cat_z[r["c"]][mi[r["d"][:7]]] += 1
    categories["z"] = [cat_z[c] for c in categories["names"]]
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

    windows = time_windows(months)
    networks = {wid: keyword_network([r for r in recs if lo <= mi[r["d"][:7]] <= hi]) for wid, (lo, hi) in windows.items()}
    waves = news_waves(recs, set(keywords["names"]), first_day)
    retitled = retitle_stats(recs, months, mi)
    dedup = {
        "rows": total_rows,
        "by_link": len(articles),
        "by_title_hash": unique_hashes,
        "retitled_articles": sum(1 for k, t in titles.items() if len(t) > 1 and "liveblog" not in k),
    }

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
            "dedup_key": "link",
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
        "dedup": dedup,
        "networks": networks,
        "waves": waves,
        "retitled": retitled,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(recs)} articles, {len(months)} months, empty streak {empty_streak} -> {os.path.relpath(OUT_FILE, ROOT)} "
          f"({os.path.getsize(OUT_FILE) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
