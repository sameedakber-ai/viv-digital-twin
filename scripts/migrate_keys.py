"""One-off migration after adding a settling cap to the campaign run specs.

Runs that settled before the cap produce identical outputs with or without it,
so their cached summaries, arrays and case directories are renamed from the old
cache key to the new one. Case directories in use by a solver are renamed once
the solver call ends. A run past the cap is not migrated.
"""

import dataclasses
import json
import os
import subprocess
import time
from pathlib import Path

from vdt.config import load_config
from vdt.experiments.common import Paths, campaign_specs, make_simulator
from vdt.experiments.e0_verify import specs as e0_specs

repo = Path(__file__).resolve().parents[1]
cfg = load_config(repo / "configs" / "default.yaml")
sim = make_simulator(cfg, Paths(repo))
specs = [s for g in campaign_specs(cfg).values() for s in g] + [
    e0_specs(cfg, sim)["free"]["production"]
]


def busy(d: Path) -> bool:
    for pid in subprocess.run(
        ["pgrep", "-x", "foamRun"], capture_output=True, text=True
    ).stdout.split():
        try:
            if os.readlink(f"/proc/{pid}/cwd") == str(d):
                return True
        except OSError:
            pass
    return False


done = set()
for s in specs:
    old = dataclasses.replace(s, max_settle_time=0.0)
    ko, kn = sim.cache_key(old), sim.cache_key(s)
    if ko == kn or ko in done:
        continue
    done.add(ko)
    j = sim.cache.path(ko)
    if j.exists():
        d = json.loads(j.read_text())
        assert d["t_record"] <= s.max_settle_time + 1e-9, s.label
        d["key"], d["data_file"] = kn, f"{kn}.npz"
        d["spec"]["max_settle_time"] = s.max_settle_time
        sim.cache.data_path(ko).rename(sim.cache.data_path(kn))
        sim.cache.path(kn).write_text(json.dumps(d, indent=1))
        j.unlink()
        print("cache", s.label, ko, "->", kn)
    od = sim.run_root / f"{old.label}_{ko}"
    if od.exists():
        while busy(od):
            time.sleep(15)
        st = od / "vdt_state.json"
        if st.exists():
            t_rec = json.loads(st.read_text()).get("t_record")
            if t_rec is not None and t_rec > s.max_settle_time + 1e-9:
                print("skip (past cap)", s.label)
                continue
        od.rename(sim.case_dir(s))
        print("dir", s.label, ko, "->", kn)
