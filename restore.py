"""Restore a compressed JSONL capture to SQLite with Python 3 and zstd on PATH."""
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys


def restore(source, target):
    with target.open("xb"):
        pass
    with sqlite3.connect(target) as db, subprocess.Popen(
        ["zstd", "-q", "-dc", "--", str(source)], stdout=subprocess.PIPE
    ) as proc:
        for line in proc.stdout:
            table, columns = json.loads(line)
            for name in [table, *columns]:
                if not re.fullmatch(r"[A-Za-z0-9_]+", name):
                    raise ValueError(name)
            data = []
            for mode, values in columns.values():
                if mode == "delta":
                    prev = 0
                    for i, value in enumerate(values):
                        if value is not None:
                            prev += value
                            values[i] = prev
                elif mode != "plain":
                    raise ValueError(mode)
                data.append(values)
            fields = ", ".join('"' + k + '"' for k in columns)
            if table == "StringIds":
                fields = '"id" INTEGER PRIMARY KEY, "value" TEXT'
            db.execute(f'CREATE TABLE "{table}" ({fields})')
            params = ", ".join("?" for _ in data)
            db.executemany(f'INSERT INTO "{table}" VALUES ({params})', zip(*data, strict=True))
        if proc.wait():
            raise ValueError("zstd decompression failed")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 restore.py capture.jsonl.zst output.sqlite")
    restore(Path(sys.argv[1]), Path(sys.argv[2]))
