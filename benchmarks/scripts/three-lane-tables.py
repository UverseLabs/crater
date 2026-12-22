"""Three-lane markdown tables from development-screen JSON (2026-11-07 protocol).

usage: python three-lane-tables.py SPEC.json

SPEC: {"files": [paths...], "case_key": optional case field ("op"),
       "competitor": {"name": "...", "cells": {"small x1": {"one_hit": ms,
       "median": ms, "p95": ms, "p99": ms}, ...}}, "lanes": [...optional order]}

Per lane: one-hit is the lane's first call of round 0; median/p95/p99 and the
sustained per-call time come from the worse round (by median) for GPU lanes
and the better round for the CPU lane. Ratios are reference / lane, so values
above 1 favor the lane.
"""
import json
import sys

ORDER = ["small", "medium", "huge", "giant"]


def pick(rounds, lane):
    mine = [r for r in rounds if r["lane"] == lane]
    if not mine:
        return None
    first = next(r["first_ms"] for r in mine if r["round"] == 0) if any(
        r["round"] == 0 for r in mine) else mine[0]["first_ms"]
    key = lambda r: r["distribution"]["median_ms"]
    chosen = min(mine, key=key) if lane == "cpu-only" else max(mine, key=key)
    d = chosen["distribution"]
    return {"one_hit": first, "median": d["median_ms"], "p95": d["p95_ms"],
            "p99": d["p99_ms"], "sustained": chosen.get("sustained_ms"),
            "samples": chosen.get("samples")}


def fmt(ms):
    if ms is None:
        return "–"
    if ms >= 100:
        return f"{ms:.1f}"
    if ms >= 10:
        return f"{ms:.2f}"
    return f"{ms:.3f}"


def ratio(a, b):
    return f"{a / b:.1f}×" if a and b else "–"


def ratios(ref, lane):
    if ref is None:
        return "n/a"
    return ", ".join(ratio(ref[k], lane[k]) for k in ("one_hit", "median", "p95", "p99"))


def main():
    spec = json.load(open(sys.argv[1]))
    case_key = spec.get("case_key")
    competitor = spec.get("competitor") or {}
    cells = {}
    for path in spec["files"]:
        data = json.load(open(path))
        cases = data["cases"] if case_key else [data]
        for case in cases:
            name = case.get(case_key) if case_key else None
            cell = (name, data["scale"], data["copies"])
            # Lane-split runs of one cell (e.g. Giant x10) are merged.
            cells.setdefault(cell, []).extend(case["rounds"])
    lanes = spec.get("lanes") or ["gpu-only", "gpu-cpu", "cpu-only"]
    head = ("| Case | Lane | One-hit ms | Median / p95 / p99 ms | Sustained ms/call "
            "| vs CPU (one-hit, med, p95, p99) | vs " + competitor.get("name", "competitor")
            + " (one-hit, med, p95, p99) |")
    print(head)
    print("|---|---|---:|---|---:|---|---|")
    names = sorted({c[0] for c in cells}, key=lambda n: (n is None, n))
    for name in names:
        for scale in ORDER:
            for copies in (1, 10):
                rounds = cells.get((name, scale, copies))
                if rounds is None:
                    continue
                cpu = pick(rounds, "cpu-only")
                label = f"{scale.capitalize()} ×{copies}"
                if name:
                    label = f"{name} {label}"
                comp = competitor.get("cells", {}).get(f"{scale} x{copies}")
                if name and comp is None:
                    comp = competitor.get("cells", {}).get(f"{name} {scale} x{copies}")
                for lane in lanes:
                    stats = pick(rounds, lane)
                    if stats is None:
                        continue
                    print(f"| {label} | `{lane}` | {fmt(stats['one_hit'])} | "
                          f"{fmt(stats['median'])} / {fmt(stats['p95'])} / {fmt(stats['p99'])} | "
                          f"{fmt(stats['sustained'])} | "
                          f"{'1×' if lane == 'cpu-only' else ratios(cpu, stats)} | "
                          f"{ratios(comp, stats)} |")
                if comp is not None and "cpu-only" not in lanes:
                    pass
    if competitor.get("cells"):
        print()
        print(f"{competitor.get('name')} reference cells (ms, one-hit / median / p95 / p99):")
        print()
        for key, c in competitor["cells"].items():
            print(f"- {key}: {fmt(c.get('one_hit'))} / {fmt(c['median'])} / "
                  f"{fmt(c['p95'])} / {fmt(c['p99'])}{' (' + c['note'] + ')' if c.get('note') else ''}")


if __name__ == "__main__":
    main()
