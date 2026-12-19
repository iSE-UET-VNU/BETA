"""BETA-OSM overnight chain (2026-12-17): steps 1 -> 2 -> 3 with nobody watching. Run from kaggle_runs_osm (a copy of
kaggle_runs), under launchd (kb/osm/install_chain.sh), with the Python that runs scheduler.py. Standard library only.

  step 1  plan.json gets the 16 beta-osmmf-* slices; scheduler.py (--only osm) runs them.
  step 2  when all 16 are finished: their libmf rows -> kb/assets_osm_input/libmf_rows.jsonl (an ok row beats an error row),
          and the one beta-osmbuild-1 slice builds the meta-feature table + encoder ON KAGGLE (kb/osm/build_slice_osm.py, the
          locked environment). Its assets are copied to kb/assets_osm/ and checked: SHA-256 against manifest_osm.json,
          beta/metafeatures.py SHA-256 against bundle/, library size, build row status ok. Any failed check HALTS the chain.
  step 3  plan.json gets the 30 beta-osm-* slices (plan_osm_step3.json); the scheduler runs them.
  done    beta_osm_results.zip (out/beta-osm*, kb/assets_osm, logs) is written here; CHAIN_STATUS.txt says DONE.

Resumable: every decision is in chain_state.json; a restart (crash, reboot, launchd) continues where it stopped. The chain
keeps one scheduler.py alive (restarted if it dies; it is started by absolute path so the OHS3 scheduler is never touched).
Crashed or refused slices are relaunched by scheduler.py itself (resume from earlier rows; a slice with 3 attempts in a row
and no new final run is marked failed and left: a run that ends with status "error" is final, as in every other table).
Stop: create STOP_CHAIN here (the chain exits; running Kaggle notebooks continue). STOP (scheduler's own) also stops it.
Status: CHAIN_STATUS.txt (plain text, rewritten every cycle); every action: chain.log.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]  # kaggle_runs_osm
KB = HERE / "kb"
sys.path.insert(0, str(HERE))
import rows  # noqa: E402  (scheduler.py's own rule for "finished")

CS = HERE / "chain_state.json"
STATUS = HERE / "CHAIN_STATUS.txt"
STEP1 = json.loads((HERE / "plan_osm_step1.json").read_text())
STEP3 = json.loads((HERE / "plan_osm_step3.json").read_text())
BUILD_SLUG = "beta-osmbuild-1"
LIB_IDS = sorted({d for s in STEP1 for d in s["datasets"]})
SCHED = str(HERE / "scheduler.py")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def hanoi():
    return time.strftime("%H:%M %d %b", time.gmtime(time.time() + 7 * 3600)) + " Hanoi"


def log(msg):
    line = f"{now()} {msg}"
    print(line, flush=True)
    with open(HERE / "chain.log", "a") as fh:
        fh.write(line + "\n")


def notify(msg):
    try:
        subprocess.run(["osascript", "-e", f'display notification "{msg[:180]}" with title "BETA-OSM chain"'], timeout=10,
                       capture_output=True)
    except Exception:
        pass


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p, default):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def add_to_plan(slices):
    """Append slices whose slug plan.json does not have yet (atomic write; the scheduler re-reads plan.json every cycle)."""
    plan = load(HERE / "plan.json", [])
    have = {s["slug"] for s in plan}
    new = [s for s in slices if s["slug"] not in have]
    if new:
        tmp = HERE / "plan.json.tmp"
        tmp.write_text(json.dumps(plan + new, indent=1))
        os.replace(tmp, HERE / "plan.json")
        log(f"plan.json: added {len(new)} slices ({new[0]['slug']} ...)")
    return len(new)


def phases(slugs):
    st = load(HERE / "state.json", {})
    out = {"done": [], "failed": [], "running": [], "pending": []}
    for s in slugs:
        ph = st.get(s, {}).get("phase", "pending")
        out[ph if ph in out else "pending"].append(s)
    return out


def scheduler_pids():
    r = subprocess.run(["pgrep", "-f", SCHED], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split()]


def keep_scheduler(a):
    pids = scheduler_pids()
    if pids:
        return True
    if (HERE / "STOP").exists():
        return False
    (HERE / "ALL_DONE").unlink(missing_ok=True)
    fh = open(HERE / "scheduler.out", "a")
    subprocess.Popen([sys.executable, "-I", SCHED, "--per-account", str(a.per_account), "--only", "osm", "--accounts", *a.accounts,
                      "--poll", "120"], cwd=HERE, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
    log(f"started scheduler.py (--per-account {a.per_account} --only osm --accounts {' '.join(a.accounts)})")
    return True


def libmf_rows():
    """dataset -> its best row over every attempt of every step-1 slice (ok beats error)."""
    best = {}
    for f in sorted(glob.glob(str(HERE / "out" / "beta-osmmf-*" / "results" / "libmf" / "*.jsonl"))):
        for line in Path(f).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("arm") != "libmf" or r.get("status") not in ("ok", "error"):
                continue
            d = int(r["dataset"])
            if d not in best or r["status"] == "ok" or best[d]["status"] != "ok":
                best[d] = r
    return best


def build_assets_dir():
    """kaggle's assets of the build slice, newest attempt last."""
    c = [HERE / "out" / BUILD_SLUG / "results" / "assets_osm"] + sorted((HERE / "out").glob(f"{BUILD_SLUG}.attempt*/results/assets_osm"))
    c = [p for p in c if (p / "manifest_osm.json").exists()]
    return c[0] if c else None


def halt(cs, why):
    cs["phase"] = "halted"; cs["halted"] = why; cs["halted_at"] = now()
    CS.write_text(json.dumps(cs, indent=1))
    log(f"HALTED: {why}")
    notify(f"HALTED: {why}")


def write_status(cs, a, extra=""):
    p1, p3 = phases([s["slug"] for s in STEP1]), phases([s["slug"] for s in STEP3])
    pb = phases([BUILD_SLUG])
    hb = (HERE / "HEARTBEAT").read_text().strip() if (HERE / "HEARTBEAT").exists() else "none yet"
    lines = [f"BETA-OSM chain   updated {now()} ({hanoi()})",
             f"PHASE: {cs['phase'].upper()}" + (f"   reason: {cs.get('halted')}" if cs["phase"] == "halted" else ""),
             f"step 1 library meta-features: {len(p1['done'])}/16 done, {len(p1['running'])} running, {len(p1['failed'])} failed"
             + (f" ({' '.join(p1['failed'])})" if p1["failed"] else ""),
             f"step 2 encoder build on Kaggle: {'done' if pb['done'] else 'failed' if pb['failed'] else 'running' if pb['running'] else 'waiting'}"
             + (f"; library {cs['build']['library']} datasets, lost {cs['build']['lost']}" if cs.get("build") else ""),
             f"step 3 BETA-OSM runs: {len(p3['done'])}/30 done, {len(p3['running'])} running, {len(p3['failed'])} failed"
             + (f" ({' '.join(p3['failed'])})" if p3["failed"] else ""),
             f"scheduler alive: {'yes' if scheduler_pids() else 'NO'}   scheduler heartbeat: {hb}",
             f"last chain cycle OK at {now()}"]
    if extra:
        lines.append(extra)
    STATUS.write_text("\n".join(lines) + "\n")


def results_zip():
    z = HERE / "beta_osm_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for pat in ("out/beta-osm-*/**/*", f"out/{BUILD_SLUG}*/**/*", "kb/assets_osm/*", "chain.log", "CHAIN_STATUS.txt", "scheduler.log",
                    "state.json", "kb/assets_osm_input/missing.json"):
            for f in glob.glob(str(HERE / pat), recursive=True):
                p = Path(f)
                if p.is_file() and p.stat().st_size < 50_000_000:
                    zf.write(p, p.relative_to(HERE))
    return z


def cycle(cs, a):
    ph = cs["phase"]
    if ph == "step1":
        add_to_plan(STEP1)
        p = phases([s["slug"] for s in STEP1])
        if len(p["done"]) + len(p["failed"]) < len(STEP1):
            return
        best = libmf_rows()
        ok = [d for d in LIB_IDS if d in best and best[d]["status"] == "ok"]
        bad = {d: (best[d].get("why") or "error")[:200] if d in best else "no row" for d in LIB_IDS if d not in ok}
        log(f"step 1 finished: {len(ok)}/{len(LIB_IDS)} library datasets computed, {len(bad)} not")
        I = KB / "assets_osm_input"; I.mkdir(exist_ok=True)
        (I / "libmf_rows.jsonl").write_text("".join(json.dumps(best[d]) + "\n" for d in sorted(best)))
        (I / "missing.json").write_text(json.dumps(bad, indent=1))
        if len(bad) > a.allow_lost_max:
            return halt(cs, f"{len(bad)} library datasets have no meta-features (more than {a.allow_lost_max}); see kb/assets_osm_input/missing.json")
        cs["allow_lost"] = len(bad); cs["phase"] = "build"
        add_to_plan([{"slug": BUILD_SLUG, "table": "osm", "variant": "osmbuild", "shard": 0, "datasets": [0], "runs": 1,
                      "args": ["--datasets", "0", "--seeds", "0", "--arms", "build", "--metric", "accuracy",
                               "--out", "/kaggle/working/results/osmbuild/build.jsonl", "--allow-lost", str(len(bad))]}])
        log(f"step 2: build slice added (--allow-lost {len(bad)})")
    elif ph == "build":
        p = phases([BUILD_SLUG])
        if p["failed"]:
            return halt(cs, "the encoder build slice failed 3 times on Kaggle; see out/beta-osmbuild-1*/")
        if not p["done"]:
            return
        last = rows.latest(rows.slice_lines(BUILD_SLUG)).get((0, 0, "build"), {})
        if last.get("status") != "ok":
            return halt(cs, f"encoder build ended with status {last.get('status')}: {(last.get('tail') or '')[-300:]}")
        src = build_assets_dir()
        if src is None:
            return halt(cs, "the build row is ok but its assets were not downloaded (out/beta-osmbuild-1/results/assets_osm)")
        m = json.loads((src / "manifest_osm.json").read_text())["tw36osm"]
        dst = KB / "assets_osm"; dst.mkdir(exist_ok=True)
        for n in ("library_metafeatures_osm.csv", "encoder_tw36osm.pt", "manifest_osm.json", "report_osm.json"):
            shutil.copyfile(src / n, dst / n)
        checks = {"table sha256": sha(dst / "library_metafeatures_osm.csv") == m["metafeatures_sha256"],
                  "encoder sha256": sha(dst / "encoder_tw36osm.pt") == m["encoder_sha256"],
                  "metafeatures.py = bundle's": m["metafeatures_py_sha256"] == sha(HERE / "bundle" / "beta" / "metafeatures.py"),
                  "matrix = tw36oh": m["matrix_sha256"] == sha(KB / "assets_oh" / "performance_matrix_tw36oh.csv"),
                  "library size": 838 - cs.get("allow_lost", 0) <= int(m["library"]) <= 838,
                  "same as the build row": last.get("manifest", {}).get("tw36osm", {}).get("encoder_sha256") == m["encoder_sha256"]}
        bad = [k for k, v in checks.items() if not v]
        if bad:
            return halt(cs, f"asset checks failed: {', '.join(bad)}")
        rep = json.loads((dst / "report_osm.json").read_text())
        cs["build"] = {"library": int(m["library"]), "lost": len(rep.get("library_lost", [])), "encoder_sha256": m["encoder_sha256"]}
        log(f"step 2 done: assets copied to kb/assets_osm and checked ({cs['build']})")
        cs["phase"] = "step3"
    elif ph == "step3":
        add_to_plan(STEP3)
        cs["phase"] = "runs"
    elif ph == "runs":
        add_to_plan(STEP3)
        p = phases([s["slug"] for s in STEP3])
        if len(p["done"]) + len(p["failed"]) < len(STEP3):
            return
        z = results_zip()
        cs["phase"] = "done"; cs["done_at"] = now()
        log(f"ALL DONE: {len(p['done'])} slices done, {len(p['failed'])} failed; results in {z.name}")
        notify(f"BETA-OSM done: {len(p['done'])}/30, results in {z.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accounts", nargs="+", required=True)
    ap.add_argument("--per-account", type=int, default=2)
    ap.add_argument("--allow-lost-max", type=int, default=60, help="halt if more library datasets than this have no meta-features")
    ap.add_argument("--poll", type=int, default=120)
    a = ap.parse_args()
    cs = load(CS, {"phase": "step1", "started": now()})
    log(f"chain start, phase {cs['phase']}")
    while True:
        if (HERE / "STOP_CHAIN").exists() or (HERE / "STOP").exists():
            log("STOP_CHAIN or STOP found; chain exits (Kaggle notebooks keep running)")
            write_status(cs, a, "stopped by a STOP file"); return
        if cs["phase"] in ("halted", "done"):
            write_status(cs, a, "nothing left for the chain to do" if cs["phase"] == "done" else "fix the reason above, then see README_OSM.md")
            return
        try:
            alive = keep_scheduler(a)
            cycle(cs, a)
            CS.write_text(json.dumps(cs, indent=1))
            if cs["phase"] not in ("halted", "done"):
                keep_scheduler(a)
            write_status(cs, a, "" if alive else "scheduler not running (STOP file?)")
        except Exception as e:  # a bad cycle is logged and retried; it never kills the chain
            log(f"cycle error (retry in {a.poll}s): {type(e).__name__}: {e}")
            write_status(cs, a, f"last error {now()}: {type(e).__name__}: {str(e)[:200]}")
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
