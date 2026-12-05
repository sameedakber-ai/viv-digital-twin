"""Set each cached run's `wall_time` to the solver execution time in its log.

Early runs recorded wall-clock time around the solver calls, which includes
periods when the host was asleep. The solver log is the consistent measure.
Runs whose case directory is gone are left unchanged.
"""

import json
from pathlib import Path

from vdt.simulators.openfoam import solver_seconds

repo = Path(__file__).resolve().parents[1]
cases = {
    p.name.rsplit("_", 1)[1]: p for p in (repo / "runs" / "openfoam").iterdir() if "_" in p.name
}
for j in sorted((repo / "data" / "cfd").glob("*.json")):
    d = json.loads(j.read_text())
    case = cases.get(d["key"])
    log = case / "log.foamRun" if case else None
    if log is None or not log.exists():
        print("skip", d["spec"]["label"])
        continue
    new = solver_seconds(log.read_bytes().replace(b"\x00", b"").decode(errors="replace"))
    print(f"{d['spec']['label']:24s} {d['wall_time']:9.0f} -> {new:9.0f}")
    d["wall_time"] = new
    j.write_text(json.dumps(d, indent=1))
