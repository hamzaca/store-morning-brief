"""Synthetic retail dataset with ground-truth issues.

Twelve fictional sports stores in eight French cities, 40 SKUs, 91 days of
history (2026-09-01 -> 2026-11-30). Background demand is deliberately "clean"
(bounded noise, healthy replenishment) so that every anomaly an agent should
report was injected on purpose and is recorded in the `issues` table. That
table is the benchmark's ground truth.

A brief for store S on date D reads yesterday's (D-1) sales and stock, and
today's (D) staffing, weather and local events.

Issue types
  stockout            SKU sold out yesterday (sales << forecast, closing stock 0); a nearby store has surplus
  demand_spike        SKU sold ~3x forecast yesterday, < 1.5 days of cover left; a nearby store has surplus
  promo_underperform  SKU on promotion, realised uplift < 1.2 (injected: ~1.0 vs expected 1.6)
  staff_shortage      today's planned hours 25-40% below required
  weather_shift       today's weather in the city: cold snap (<= 1 C) or heavy rain (>= 15 mm)
  local_event         high-impact event in the city today or tomorrow
"""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np

START = date(2026, 9, 1)
END = date(2026, 11, 30)
WINDOW_START = date(2026, 11, 17)   # brief dates with injected issues
WINDOW_END = END

CITIES = {  # city: (region, mean Nov temp, lat, lon)
    "Lille": ("Nord", 8.0, 50.63, 3.06), "Paris": ("IDF", 9.0, 48.86, 2.35),
    "Lyon": ("AURA", 8.5, 45.76, 4.84), "Marseille": ("Sud", 13.0, 43.30, 5.37),
    "Bordeaux": ("Sud-Ouest", 11.0, 44.84, -0.58), "Nantes": ("Ouest", 10.0, 47.22, -1.55),
    "Toulouse": ("Sud-Ouest", 10.5, 43.60, 1.44), "Strasbourg": ("Est", 6.5, 48.57, 7.75),
}

STORES = [  # id, name, city, size factor
    ("S01", "Lille Centre", "Lille", 1.1), ("S02", "Villeneuve-d'Ascq", "Lille", 1.4),
    ("S03", "Paris La Defense", "Paris", 1.6), ("S04", "Paris Madeleine", "Paris", 1.2),
    ("S05", "Lyon Part-Dieu", "Lyon", 1.3), ("S06", "Lyon Confluence", "Lyon", 1.0),
    ("S07", "Marseille Bonneveine", "Marseille", 1.2), ("S08", "Marseille Grand Littoral", "Marseille", 0.9),
    ("S09", "Bordeaux Lac", "Bordeaux", 1.1), ("S10", "Nantes Atlantis", "Nantes", 1.0),
    ("S11", "Toulouse Purpan", "Toulouse", 1.0), ("S12", "Strasbourg Centre", "Strasbourg", 0.9),
]

# sku, name, category, price, base units/day, cold sensitivity, rain sensitivity
PRODUCTS = [
    ("RUN-001", "Road running shoes", "running", 89.99, 6, 0, -0.2),
    ("RUN-002", "Trail running shoes", "running", 99.99, 3, 0, -0.1),
    ("RUN-003", "Energy gels x4", "running", 6.99, 10, 0, 0),
    ("RUN-004", "Running tights", "running", 24.99, 4, 0.3, 0),
    ("RUN-005", "Reflective running vest", "running", 14.99, 3, 0, 0),
    ("RUN-006", "Running socks x2", "running", 7.99, 8, 0, 0),
    ("RUN-007", "Running cap", "running", 12.99, 3, 0, 0),
    ("CYC-001", "City bike", "cycling", 299.0, 1, -0.2, -0.4),
    ("CYC-002", "Bike light set", "cycling", 19.99, 5, 0, 0),
    ("CYC-003", "Inner tube 700c", "cycling", 5.99, 9, 0, 0),
    ("CYC-004", "Winter cycling gloves", "cycling", 17.99, 2, 0.8, 0),
    ("CYC-005", "Bike lock", "cycling", 24.99, 3, 0, 0),
    ("HIK-001", "Waterproof hiking jacket", "hiking", 79.99, 3, 0.3, 0.8),
    ("HIK-002", "Packable rain jacket", "hiking", 29.99, 4, 0, 1.2),
    ("HIK-003", "Hiking boots", "hiking", 69.99, 3, 0.2, 0.2),
    ("HIK-004", "Fleece jacket", "hiking", 19.99, 7, 0.7, 0),
    ("HIK-005", "Trekking poles", "hiking", 24.99, 1.5, 0, -0.2),
    ("SKI-001", "Ski jacket", "winter", 99.99, 2, 1.0, 0),
    ("SKI-002", "Ski gloves", "winter", 24.99, 3, 1.0, 0),
    ("SKI-003", "Thermal base layer", "winter", 14.99, 6, 1.0, 0),
    ("SKI-004", "Beanie", "winter", 7.99, 6, 0.9, 0),
    ("SKI-005", "Ski goggles", "winter", 39.99, 1.5, 0.6, 0),
    ("SKI-006", "Kids snow boots", "winter", 34.99, 2, 0.9, 0),
    ("FIT-001", "Yoga mat", "fitness", 14.99, 6, 0.1, 0.2),
    ("FIT-002", "Dumbbells 2x5kg", "fitness", 29.99, 3, 0.1, 0.1),
    ("FIT-003", "Resistance bands", "fitness", 9.99, 5, 0, 0),
    ("FIT-004", "Protein bars x12", "fitness", 12.99, 5, 0, 0),
    ("SWI-001", "Swim goggles", "swimming", 9.99, 5, -0.2, 0),
    ("SWI-002", "Swimsuit", "swimming", 19.99, 3, -0.3, 0),
    ("SWI-003", "Swim cap", "swimming", 4.99, 4, -0.2, 0),
    ("FOO-001", "Football size 5", "football", 12.99, 5, 0, -0.2),
    ("FOO-002", "Football boots", "football", 49.99, 3, 0, 0),
    ("FOO-003", "Shin guards", "football", 9.99, 4, 0, 0),
    ("FOO-004", "Football jersey", "football", 24.99, 3, 0, 0),
    ("BAS-001", "Basketball", "basketball", 19.99, 2, 0, 0),
    ("CAM-001", "2-person tent", "camping", 59.99, 1, -0.4, -0.3),
    ("CAM-002", "Sleeping bag", "camping", 39.99, 1, 0, 0),
    ("CAM-003", "Head torch", "camping", 14.99, 3, 0, 0),
    ("TEN-001", "Tennis balls x3", "racket", 6.99, 5, 0, -0.3),
    ("PAD-001", "Padel racket", "racket", 59.99, 1.5, 0, 0),
]

WEEKDAY = [0.8, 0.8, 1.0, 0.85, 1.0, 1.7, 0.9]  # Mon..Sun


def _days(a: date, b: date):
    d = a
    while d <= b:
        yield d
        d += timedelta(days=1)


def _neighbors(store_id: str) -> list[str]:
    me = next(s for s in STORES if s[0] == store_id)
    _, _, lat, lon = CITIES[me[2]]
    others = []
    for sid, _, city, _ in STORES:
        if sid == store_id:
            continue
        _, _, la, lo = CITIES[city]
        others.append((math.hypot(la - lat, (lo - lon) * math.cos(math.radians(lat))), sid))
    return [sid for _, sid in sorted(others)[:3]]


def generate(db_path: str | Path, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    days = list(_days(START, END))
    window = list(_days(WINDOW_START, WINDOW_END))

    # ---- weather: smooth seasonal trend + bounded noise (no natural extremes) ----
    weather: dict[tuple[str, date], dict] = {}
    for city, (_, nov_mean, _, _) in CITIES.items():
        for i, d in enumerate(days):
            trend = nov_mean + 9.0 * (1 - i / (len(days) - 1))   # ~+9C in early Sept
            temp = float(np.clip(trend + rng.normal(0, 1.5), 3.0, 30.0))
            rain = float(np.clip(rng.gamma(0.6, 4.0) if rng.random() < 0.4 else 0.0, 0, 11.0))
            weather[(city, d)] = {"temp_c": round(temp, 1), "rain_mm": round(rain, 1)}
    # inject 1-2 weather shifts per city inside the window
    for city in CITIES:
        for d in rng.choice(window[1:], size=int(rng.integers(1, 3)), replace=False):
            d = date.fromisoformat(str(d))
            if rng.random() < 0.5:
                prev = weather[(city, d - timedelta(days=1))]["temp_c"]
                weather[(city, d)] = {"temp_c": round(float(min(1.0, prev - 7.0)), 1), "rain_mm": 0.0, "shift": "cold_snap"}
            else:
                weather[(city, d)] = {"temp_c": weather[(city, d)]["temp_c"], "rain_mm": round(float(rng.uniform(16, 28)), 1),
                                      "shift": "heavy_rain"}
    for w in weather.values():
        w["condition"] = ("heavy rain" if w["rain_mm"] >= 15 else "rain" if w["rain_mm"] >= 3 else
                          "light rain" if w["rain_mm"] > 0 else "cold and dry" if w["temp_c"] <= 2 else "dry")

    # ---- events ----
    events = []  # (city, date, name, kind, impact, categories)
    for city in CITIES:
        for d in rng.choice(window, size=int(rng.integers(1, 3)), replace=False):
            d = date.fromisoformat(str(d))
            if rng.random() < 0.55:
                events.append((city, d, f"{city} half-marathon", "race", "high", ["running"]))
            else:
                events.append((city, d, f"{city} derby football match", "match", "high", ["football"]))
        # low-impact noise events the brief should NOT escalate
        d = date.fromisoformat(str(rng.choice(window)))
        events.append((city, d, f"Community yoga morning ({city})", "community", "low", ["fitness"]))

    # ---- baseline forecast, sales, stock ----
    prod_by_sku = {p[0]: p for p in PRODUCTS}
    daily: dict[tuple[str, str, date], dict] = {}
    for sid, _, city, size in STORES:
        for sku, _, cat, _, base, cold_s, rain_s in PRODUCTS:
            target = None
            stock = None
            for d in days:
                w = weather[(city, d)]
                f = base * size * WEEKDAY[d.weekday()]
                f *= math.exp(cold_s * (12.0 - w["temp_c"]) / 12.0)
                if w["rain_mm"] > 5:
                    f *= max(0.3, 1 + rain_s * 0.5)
                for (ec, ed, _, _, imp, cats) in events:
                    if ec == city and cat in cats and imp == "high" and 0 <= (ed - d).days <= 2:
                        f *= 1.4
                f = max(f, 0.3)
                if target is None:
                    target = round(base * size * 12)
                    stock = target
                if d.weekday() in (0, 3):           # replenishment Mon & Thu
                    stock = max(stock, target)
                sales = min(stock, int(round(f * float(np.clip(rng.lognormal(0, 0.12), 0.75, 1.3)))))
                stock -= sales
                daily[(sid, sku, d)] = {"forecast": round(f, 1), "sales": sales, "stock_end": stock}

    # ---- staffing ----
    staffing: dict[tuple[str, date], dict] = {}
    for sid, _, _, _ in STORES:
        for d in days:
            units = sum(daily[(sid, p[0], d)]["forecast"] for p in PRODUCTS)
            req = round(30 + units * 0.35)
            planned = round(req * float(rng.uniform(0.95, 1.08)))
            staffing[(sid, d)] = {"required_hours": req, "planned_hours": planned}

    # ---- inject store-level issues ----
    issues = []
    promos = []
    used: dict[str, set] = {s[0]: set() for s in STORES}

    locked: set[tuple[str, str, date]] = set()   # rows already shaped by an injection

    def pick_sku(sid, y, min_fc):
        cands = [p[0] for p in PRODUCTS
                 if p[0] not in used[sid] and (sid, p[0], y) not in locked
                 and daily[(sid, p[0], y)]["forecast"] >= min_fc]
        if not cands:
            return None
        sku = str(rng.choice(cands))
        used[sid].add(sku)
        return sku

    def give_neighbor_surplus(sid, sku, y):
        locked.add((sid, sku, y))
        nb = next((n for n in _neighbors(sid) if (n, sku, y) not in locked), _neighbors(sid)[0])
        locked.add((nb, sku, y))
        row = daily[(nb, sku, y)]
        row["stock_end"] = max(row["stock_end"], int(round(prod_by_sku[sku][4] * 8 + 20)))
        return nb

    for sid, _, city, _ in STORES:
        for D in window:
            Y = D - timedelta(days=1)
            kinds = rng.choice(["stockout", "demand_spike", "promo_underperform", "staff_shortage"],
                               size=2, replace=False, p=[0.32, 0.26, 0.22, 0.20])
            for kind in kinds:
                if kind == "staff_shortage":
                    st = staffing[(sid, D)]
                    gap = float(rng.uniform(0.25, 0.40))
                    st["planned_hours"] = round(st["required_hours"] * (1 - gap))
                    issues.append((sid, D, "staff_shortage", None, 3 if gap >= 0.3 else 2,
                                   {"required_hours": st["required_hours"], "planned_hours": st["planned_hours"]}))
                    continue
                sku = pick_sku(sid, Y, 5 if kind == "demand_spike" else 4)
                if sku is None:
                    continue
                row = daily[(sid, sku, Y)]
                fc = row["forecast"]
                if kind == "stockout":
                    row["sales"] = int(round(fc * 0.25))
                    row["stock_end"] = 0
                    nb = give_neighbor_surplus(sid, sku, Y)
                    sev = 3 if prod_by_sku[sku][4] >= 5 else 2
                    issues.append((sid, D, "stockout", sku, sev, {"forecast": fc, "sales": row["sales"], "neighbor": nb}))
                elif kind == "demand_spike":
                    row["sales"] = int(round(fc * 3))
                    row["stock_end"] = int(round(fc * 1.2))
                    nb = give_neighbor_surplus(sid, sku, Y)
                    issues.append((sid, D, "demand_spike", sku, 2, {"forecast": fc, "sales": row["sales"], "neighbor": nb}))
                elif kind == "promo_underperform":
                    locked.add((sid, sku, Y))
                    base_fc = fc
                    row["forecast"] = round(base_fc * 1.6, 1)
                    row["sales"] = int(round(base_fc * 0.95))
                    promos.append((sid, sku, (Y - timedelta(days=3)).isoformat(), (D + timedelta(days=3)).isoformat(), 20, 1.6))
                    issues.append((sid, D, "promo_underperform", sku, 2,
                                   {"forecast": row["forecast"], "sales": row["sales"], "expected_uplift": 1.6}))

    # healthy promos (should NOT be flagged; the few that still land under 1.2 are labelled below)
    for sid, _, _, _ in STORES:
        for _ in range(2):
            sku = str(rng.choice([p[0] for p in PRODUCTS if p[0] not in used[sid]]))
            used[sid].add(sku)
            s = WINDOW_START + timedelta(days=int(rng.integers(0, 6)))
            promos.append((sid, sku, s.isoformat(), (s + timedelta(days=10)).isoformat(), 15, 1.4))
            for d in _days(s, min(s + timedelta(days=10), END)):
                r = daily[(sid, sku, d)]
                r["forecast"] = round(r["forecast"] * 1.4, 1)
                r["sales"] = int(round(r["forecast"] * float(rng.uniform(0.95, 1.1))))

    # ---- any other promo day under the 1.2 rule (integer sales on low-volume SKUs, noise) ----
    # The label must match what get_active_promos shows, or a correct agent is scored as wrong.
    labelled = {(s, d, k) for s, d, t, k, _, _ in issues if t == "promo_underperform"}
    for sid, sku, start, end, _, expected in promos:
        for D in window:
            Y = D - timedelta(days=1)
            row = daily[(sid, sku, Y)]
            if start <= Y.isoformat() <= end and (sid, D, sku) not in labelled \
                    and round(row["sales"] / (row["forecast"] / expected), 2) < 1.2:
                issues.append((sid, D, "promo_underperform", sku, 2,
                               {"forecast": row["forecast"], "sales": row["sales"], "expected_uplift": expected}))

    # ---- city-level ground truth (weather, events) ----
    for sid, _, city, _ in STORES:
        for D in window:
            w = weather[(city, D)]
            if w.get("shift"):
                issues.append((sid, D, "weather_shift", None, 2,
                               {"shift": w["shift"], "temp_c": w["temp_c"], "rain_mm": w["rain_mm"]}))
            for (ec, ed, name, kind, imp, cats) in events:
                if ec == city and imp == "high" and 0 <= (ed - D).days <= 1:
                    issues.append((sid, D, "local_event", None, 2, {"event": name, "date": ed.isoformat(), "categories": cats}))

    # ---- write ----
    con = sqlite3.connect(db_path)
    con.executescript("""
    CREATE TABLE stores (store_id TEXT PRIMARY KEY, name TEXT, city TEXT, region TEXT, size REAL, neighbors TEXT);
    CREATE TABLE products (sku TEXT PRIMARY KEY, name TEXT, category TEXT, price REAL, base_demand REAL);
    CREATE TABLE weather (city TEXT, date TEXT, temp_c REAL, rain_mm REAL, condition TEXT, PRIMARY KEY (city, date));
    CREATE TABLE events (city TEXT, date TEXT, name TEXT, kind TEXT, impact TEXT, categories TEXT);
    CREATE TABLE promos (store_id TEXT, sku TEXT, start TEXT, end TEXT, discount_pct REAL, expected_uplift REAL);
    CREATE TABLE daily (store_id TEXT, sku TEXT, date TEXT, forecast REAL, sales INTEGER, stock_end INTEGER,
                        PRIMARY KEY (store_id, sku, date));
    CREATE TABLE staffing (store_id TEXT, date TEXT, required_hours REAL, planned_hours REAL, PRIMARY KEY (store_id, date));
    CREATE TABLE issues (issue_id TEXT PRIMARY KEY, store_id TEXT, date TEXT, type TEXT, sku TEXT, severity INTEGER, detail TEXT);
    """)
    con.executemany("INSERT INTO stores VALUES (?,?,?,?,?,?)",
                    [(s, n, c, CITIES[c][0], z, json.dumps(_neighbors(s))) for s, n, c, z in STORES])
    con.executemany("INSERT INTO products VALUES (?,?,?,?,?)", [p[:5] for p in PRODUCTS])
    con.executemany("INSERT INTO weather VALUES (?,?,?,?,?)",
                    [(c, d.isoformat(), w["temp_c"], w["rain_mm"], w["condition"]) for (c, d), w in weather.items()])
    con.executemany("INSERT INTO events VALUES (?,?,?,?,?,?)",
                    [(c, d.isoformat(), n, k, i, json.dumps(cats)) for c, d, n, k, i, cats in events])
    con.executemany("INSERT INTO promos VALUES (?,?,?,?,?,?)", promos)
    con.executemany("INSERT INTO daily VALUES (?,?,?,?,?,?)",
                    [(s, k, d.isoformat(), v["forecast"], v["sales"], v["stock_end"]) for (s, k, d), v in daily.items()])
    con.executemany("INSERT INTO staffing VALUES (?,?,?,?)",
                    [(s, d.isoformat(), v["required_hours"], v["planned_hours"]) for (s, d), v in staffing.items()])
    con.executemany("INSERT INTO issues VALUES (?,?,?,?,?,?,?)",
                    [(f"{s}-{d.isoformat()}-{i:02d}", s, d.isoformat(), t, k, sev, json.dumps(det))
                     for i, (s, d, t, k, sev, det) in enumerate(issues)])
    con.commit()
    con.close()
    from collections import Counter
    return {"db": str(db_path), "stores": len(STORES), "products": len(PRODUCTS), "days": len(days),
            "issues": len(issues), "issue_types": dict(Counter(i[2] for i in issues))}
