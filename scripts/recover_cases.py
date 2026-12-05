"""After a crash or reboot: remove time directories with empty files in unfinished cases.

A hard stop can leave the last written times with zero-length files. Those
directories are deleted (with every later time), so the case restarts from its
last complete write. Cached (finished) runs are not touched.

Usage: uv run python scripts/recover_cases.py [--dry-run]
"""

import json
import shutil
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
cached = {json.loads(p.read_text())["key"] for p in (repo / "data" / "cfd").glob("*.json")}
dry = "--dry-run" in sys.argv
for case in sorted((repo / "runs" / "openfoam").iterdir()):
    if "_" not in case.name or case.name.rsplit("_", 1)[1] in cached or not case.is_dir():
        continue
    times = sorted(
        (d for d in case.iterdir() if d.is_dir() and d.name.replace(".", "", 1).isdigit()),
        key=lambda d: float(d.name),
    )
    bad = [
        d
        for d in times
        if float(d.name) > 0 and any(f.stat().st_size == 0 for f in d.rglob("*") if f.is_file())
    ]
    first_bad = float(bad[0].name) if bad else None
    drop = [d for d in times if first_bad is not None and float(d.name) >= first_bad]
    keep = [d for d in times if d not in drop]
    print(
        f"{case.name}: {len(drop)} bad time dirs, resume from {keep[-1].name if keep else 'none'}"
    )
    if not dry:
        for d in drop:
            shutil.rmtree(d)
