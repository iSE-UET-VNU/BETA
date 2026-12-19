"""BETA-OSM step 2 as a Kaggle slice (beta-osmbuild), so the encoder is trained once, in the locked environment of every other
run (Python 3.11, torch 2.9.1+cpu), not on a laptop. Called like run_rq1.py by the runner notebook:

  --datasets 0 --seeds 0 --arms build --out /kaggle/working/results/osmbuild/build.jsonl [--allow-lost N]

It runs /tmp/cln/build_osm_assets.py on the embedded step-1 rows (/tmp/cln/libmf_rows.jsonl) with the embedded tw36oh matrix,
pipelines and manifest (/tmp/cln), BETA_SRC=/tmp/src (the bundle with the overlay), and writes the assets to
/kaggle/working/results/assets_osm/. Its one row: {dataset 0, seed 0, arm "build", status ok|error, manifest, report, tail}.
Any failed check in build_osm_assets.py gives status "error" with its message, and no assets are used."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CLN = Path("/tmp/cln")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=int, nargs="+", default=[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--arms", nargs="+", default=["build"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-lost", type=int, default=0)
    ap.add_argument("--feature-set", default="all")
    a, _ignored = ap.parse_known_args()  # --metric, --data-dir, --splits-dir, --predictions from the runner: unused
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and any(json.loads(l).get("status") in ("ok", "error") for l in out.read_text().splitlines() if l.strip()):
        print("build row already final; nothing to do"); return
    assets = out.parent.parent / "assets_osm"
    t0 = time.time()
    env = dict(os.environ, BETA_SRC="/tmp/src")
    p = subprocess.run([sys.executable, "-I", str(CLN / "build_osm_assets.py"), "--rows", str(CLN / "libmf_rows.jsonl"),
                        "--assets-oh", str(CLN), "--out", str(assets), "--allow-lost", str(a.allow_lost), "--feature-set", a.feature_set],
                       capture_output=True, text=True, env=env, timeout=3 * 3600)
    print(p.stdout[-4000:]); print(p.stderr[-4000:], file=sys.stderr)
    row = {"dataset": 0, "seed": 0, "arm": "build", "seconds": round(time.time() - t0, 1), "tail": (p.stdout + p.stderr)[-1500:]}
    if p.returncode == 0 and (assets / "manifest_osm.json").exists():
        row.update(status="ok", manifest=json.loads((assets / "manifest_osm.json").read_text()),
                   report=json.loads((assets / "report_osm.json").read_text()))
    else:
        row.update(status="error", why=f"build_osm_assets.py exit {p.returncode}")
    with open(out, "a") as fh:
        fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
