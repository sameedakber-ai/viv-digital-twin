"""Fill up to N concurrent OpenFOAM processes with pending runs, in priority order.

Used during the campaign to share the CPU with E0 runs started by other
processes. A run is started when its fixed-cylinder initial condition is cached,
it is not cached itself, no solver process is working in its case directory and
it is not in the exclusion list. The cap counts every foamRun process on the
machine plus the runs this script has started.

Usage: uv run python scripts/orchestrate.py [--cap 3] [--exclude LABEL ...]
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import threading
import time
from pathlib import Path

from vdt.config import load_config
from vdt.experiments.common import Paths, campaign_specs, make_simulator
from vdt.experiments.e0_verify import specs as e0_specs

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("orchestrate")


def foam_dirs() -> list[str]:
    out = subprocess.run(["pgrep", "-x", "foamRun"], capture_output=True, text=True).stdout.split()
    dirs = []
    for pid in out:
        try:
            dirs.append(os.readlink(f"/proc/{pid}/cwd"))
        except OSError:
            pass
    return dirs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=3)
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    cfg = load_config(repo / "configs" / "default.yaml")
    paths = Paths(repo)
    sim = make_simulator(cfg, paths)
    e0 = e0_specs(cfg, sim)
    camp = campaign_specs(cfg)
    # E0 first (fixed cylinders, then the free-vibration checks), then the campaign
    order = [e0["fixed"]["time"], e0["fixed"]["mesh"], e0["free"]["production"]]
    order += [e0["free"]["mesh"], e0["free"]["time"]]
    # training runs spread over the range first, then truth, interpolation, extrapolation
    train = sorted(camp["train"], key=lambda s: abs(s.ur - 5.4))
    order += train + camp["truth"] + camp["interp"] + camp["extrap"]
    seen, todo = set(), []
    for s in order:
        k = sim.cache_key(s)
        if k not in seen and s.label not in a.exclude:
            seen.add(k)
            todo.append(s)
    running: dict[str, threading.Thread] = {}
    failed: list[str] = []

    def work(spec) -> None:
        for attempt in range(cfg.compute.max_retries + 1):
            try:
                r = sim.run(spec)
                log.info(
                    "%s done: settled=%s wall=%.0fs stats=%s",
                    spec.label,
                    r.settled,
                    r.wall_time,
                    {k: round(v, 4) for k, v in r.stats.items()},
                )
                return
            except Exception as exc:
                log.warning("%s attempt %d failed: %s", spec.label, attempt + 1, exc)
        failed.append(spec.label)

    while True:
        running = {k: t for k, t in running.items() if t.is_alive()}
        pending = [
            s for s in todo if sim.cache.get(sim.cache_key(s)) is None and s.label not in failed
        ]
        if not pending and not running:
            break
        active = foam_dirs()
        mine = {str(sim.case_dir(s)) for s in todo if s.label in running}
        others = [d for d in active if d not in mine]
        if len(running) + len(others) < a.cap:
            for s in pending:
                if s.label in running:
                    continue
                if str(sim.case_dir(s)) in active:
                    continue
                init = sim.fixed_spec(s.mesh, s.time)
                if s.kind != "fixed" and sim.cache.get(sim.cache_key(init)) is None:
                    continue
                t = threading.Thread(target=work, args=(s,), daemon=False)
                t.start()
                running[s.label] = t
                log.info("started %s (others %d, mine %d)", s.label, len(others), len(running))
                break
        time.sleep(20)
    log.info("finished; failed: %s", failed)


if __name__ == "__main__":
    main()
