"""Download the sampled CFD arrays (data/cfd/*.npz) from the GitHub release.

The run summaries (data/cfd/*.json) are in the repository; each names its array
file. Files already present are skipped. Uses `gh release download` when the
GitHub CLI is available (needed while the repository is private), else plain
HTTPS from the public release.

Usage: uv run python scripts/fetch_data.py [--tag data-v1] [--repo OWNER/NAME]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data" / "cfd"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="data-v1")
    ap.add_argument("--repo", default="sameedakber-ai/viv-digital-twin")
    a = ap.parse_args()
    need = []
    for p in sorted(DATA.glob("*.json")):
        f = json.loads(p.read_text())["data_file"]
        if not (DATA / f).exists():
            need.append(f)
    print(f"{len(need)} files to download")
    for f in need:
        if shutil.which("gh"):
            subprocess.run(
                [
                    "gh",
                    "release",
                    "download",
                    a.tag,
                    "--repo",
                    a.repo,
                    "--pattern",
                    f,
                    "--dir",
                    str(DATA),
                ],
                check=True,
            )
        else:
            url = f"https://github.com/{a.repo}/releases/download/{a.tag}/{f}"
            urllib.request.urlretrieve(url, DATA / f)
        print("ok", f)


if __name__ == "__main__":
    main()
