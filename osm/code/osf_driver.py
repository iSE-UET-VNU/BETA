"""OSF driver (2026-12-19): after the OSF build slice finishes, copy its assets to kb/assets_osf, check them, then add the 30 OSF slices
(same order and arguments as plan_osm_step3.json, arm OSF, loser-first) to plan.json. Run from kaggle_runs_osm; stops when done or on a check failure.
Log: osf_driver.log."""
import copy, hashlib, json, os, shutil, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parents[2]
BUILD = "beta-osmbuild-osf"


def log(m):
    with open(HERE / "osf_driver.log", "a") as f: f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + m + "\n")


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def add(slices):
    plan = json.loads((HERE / "plan.json").read_text()); have = {s["slug"] for s in plan}
    new = [s for s in slices if s["slug"] not in have]
    if new:
        tmp = HERE / "plan.json.tmp"; tmp.write_text(json.dumps(plan + new, indent=1)); os.replace(tmp, HERE / "plan.json")
    return len(new)


build = {"slug": BUILD, "table": "osm", "variant": "osfbuild", "shard": 0, "datasets": [0], "runs": 1,
         "args": ["--datasets", "0", "--seeds", "0", "--arms", "build", "--metric", "accuracy", "--out", "/kaggle/working/results/osmbuild/build.jsonl",
                  "--allow-lost", "16", "--feature-set", "osf"]}
log(f"build slice added: {add([build])}")
while True:
    time.sleep(120)
    st = json.loads((HERE / "state.json").read_text()).get(BUILD, {})
    if st.get("phase") == "failed": log("build slice failed; stop"); sys.exit(1)
    src = HERE / "out" / BUILD / "results" / "assets_osm"
    if st.get("phase") == "done" and (src / "manifest_osm.json").exists():
        break
m = json.loads((src / "manifest_osm.json").read_text())["tw36osm"]
dst = HERE / "kb" / "assets_osf"; dst.mkdir(exist_ok=True)
for n in ("library_metafeatures_osm.csv", "encoder_tw36osm.pt", "manifest_osm.json", "report_osm.json"): shutil.copyfile(src / n, dst / n)
ok = sha(dst / "library_metafeatures_osm.csv") == m["metafeatures_sha256"] and sha(dst / "encoder_tw36osm.pt") == m["encoder_sha256"]
rep = json.loads((dst / "report_osm.json").read_text())
log(f"assets copied; sha ok={ok}; library={m['library']}; encoder_input_dim={rep.get('encoder_input_dim')}")
if not ok or rep.get("encoder_input_dim") != 41: log("CHECK FAILED (sha or input_dim != 41); not launching OSF runs"); sys.exit(2)
slices = []
for s in json.loads((HERE / "plan_osm_step3.json").read_text()):
    s = copy.deepcopy(s); s["slug"] = s["slug"].replace("beta-osm-", "beta-osf-"); s["variant"] = "osf"
    s["args"] = [x.replace("results/osm/osm.jsonl", "results/osf/osf.jsonl") for x in s["args"]]
    s["args"] = ["OSF" if x == "OSM" else x for x in s["args"]]
    slices.append(s)
log(f"OSF run slices added: {add(slices)}")
