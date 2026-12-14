#!/usr/bin/env python3
"""Summarize CUDA kernels and synchronization within the marked PP and TG ranges."""
from collections import defaultdict
from pathlib import Path
import re
import sqlite3
import sys


def merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def length(intervals):
    return sum(end - start for start, end in intervals)


def overlap(left, right):
    left_iter, right_iter = iter(left), iter(right)
    a, b = next(left_iter, None), next(right_iter, None)
    total = 0
    while a is not None and b is not None:
        total += max(0, min(a[1], b[1]) - max(a[0], b[0]))
        if a[1] <= b[1]:
            a = next(left_iter, None)
        else:
            b = next(right_iter, None)
    return total


def names_and_ranges(conn, table, name_col, lo, hi):
    rows = conn.execute(
        f"""SELECT MAX(e.start, ?), MIN(e.end, ?), s.value
            FROM {table} e LEFT JOIN StringIds s ON e.{name_col} = s.id
            WHERE e.end > ? AND e.start < ?""", (lo, hi, lo, hi),
    )
    return list(rows)


def print_top(rows, limit):
    totals = defaultdict(lambda: [0, 0])
    for start, end, name in rows:
        key = re.sub(r"\s+", " ", name or "?")
        totals[key][0] += end - start
        totals[key][1] += 1
    for name, (duration, count) in sorted(totals.items(), key=lambda item: item[1][0], reverse=True)[:limit]:
        print(f"  {duration/1e6:10.2f} ms {count:8} calls {duration/max(1,count)/1e3:8.2f} us | {name[:210]}")


def main(path):
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    regions = conn.execute(
        """SELECT e.start, e.end, COALESCE(e.text, s.value)
           FROM NVTX_EVENTS e LEFT JOIN StringIds s ON e.textId = s.id
           WHERE e.end IS NOT NULL AND
                 (COALESCE(e.text, s.value) LIKE 'PP %' OR COALESCE(e.text, s.value) LIKE 'TG %')
           ORDER BY e.start"""
    ).fetchall()
    if len(regions) != 2:
        raise RuntimeError(f"expected two PP/TG regions, got {regions}")
    for lo, hi, name in regions:
        kernels = names_and_ranges(conn, "CUPTI_ACTIVITY_KIND_KERNEL", "shortName", lo, hi)
        apis = names_and_ranges(conn, "CUPTI_ACTIVITY_KIND_RUNTIME", "nameId", lo, hi)
        gpu = [(a, b) for a, b, _ in kernels]
        for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
            if table in tables:
                gpu.extend(conn.execute(
                    f"SELECT MAX(start, ?), MIN(end, ?) FROM {table} WHERE end > ? AND start < ?",
                    (lo, hi, lo, hi),
                ))
        busy = merge(gpu)
        sync = merge((a, b) for a, b, f in apis if f and "Synchronize" in f)
        duration = hi - lo
        print(f"\n{name} | {duration/1e6:.2f} ms elapsed")
        print(f"GPU active {length(busy)/1e6:.2f} ms ({length(busy)/duration:.1%})")
        print(f"CUDA sync {length(sync)/1e6:.2f} ms including {(length(sync)-overlap(sync,busy))/1e6:.2f} ms without GPU activity")
        print("GPU kernels by accumulated device time")
        print_top(kernels, 28)
        print("CUDA API calls by accumulated host time")
        print_top(apis, 14)


if __name__ == "__main__":
    main(sys.argv[1])
